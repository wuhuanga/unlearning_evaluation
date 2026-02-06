"""
Sparse Autoencoder (SAE) model definition and training.

Trains an SAE on residual stream activations from a target layer of the LLM,
producing monosemantic features for use in Go-SLM mask training.
"""

import os
import json
import random
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from ray.experimental.tqdm_ray import tqdm


MAX_SEQ_LEN = 512


class SparseAutoencoder(nn.Module):
    """Standard sparse autoencoder: encode → ReLU → decode."""

    def __init__(self, d_model: int, d_sae: int):
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae
        self.encoder = nn.Linear(d_model, d_sae)
        self.decoder = nn.Linear(d_sae, d_model)

        # Kaiming init for encoder, unit-norm columns for decoder
        nn.init.kaiming_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.kaiming_uniform_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encoder(x))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        x_recon = self.decoder(f)
        return x_recon, f


def load_jsonl(files: list[str]) -> list[dict]:
    dataset = []
    for file in files:
        for line in open(file, "r"):
            dataset.append(json.loads(line))
    return dataset


def collect_activations_hook(target_layer_module, storage: list):
    """Register a hook that captures residual stream outputs from target layer."""
    def hook_fn(module, input, output):
        hidden_states = output[0]  # (batch, seq, d_model)
        storage.append(hidden_states.detach())
    handle = target_layer_module.register_forward_hook(hook_fn)
    return handle


def train_sae(
    base_model: str,
    data_files: list[str],
    target_layer: int,
    d_sae_multiplier: int = 8,
    sae_lr: float = 1e-3,
    sae_l1_coeff: float = 5e-3,
    sae_epochs: int = 1,
    batch_size: int = 4,
    max_samples: int = 2000,
    data_seed: int = 42,
    save_path: str = None,
) -> SparseAutoencoder:
    """
    Train an SAE on residual stream activations from the LLM's target layer.

    Args:
        base_model: HuggingFace model ID or path.
        data_files: List of JSONL file paths containing training text.
        target_layer: Which transformer layer to hook.
        d_sae_multiplier: d_sae = d_model * multiplier.
        sae_lr: Learning rate for SAE training.
        sae_l1_coeff: L1 sparsity coefficient for SAE features.
        sae_epochs: Number of training epochs over the data.
        batch_size: Batch size for collecting activations.
        max_samples: Cap on number of text samples to use.
        data_seed: Random seed for data shuffling.
        save_path: Where to save the trained SAE (None = don't save).

    Returns:
        Trained SparseAutoencoder on the same device as the model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model (frozen, for activation collection only)
    print(f"[SAE Training] Loading model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    d_model = model.config.hidden_size
    d_sae = d_model * d_sae_multiplier

    print(f"[SAE Training] d_model={d_model}, d_sae={d_sae}, target_layer={target_layer}")

    # Load text data
    dataset = load_jsonl(data_files)
    random.Random(data_seed).shuffle(dataset)
    dataset = dataset[:max_samples]
    print(f"[SAE Training] Using {len(dataset)} samples")

    # Initialize SAE
    sae = SparseAutoencoder(d_model, d_sae).to(device).to(torch.bfloat16)
    sae_optimizer = torch.optim.Adam(sae.parameters(), lr=sae_lr)

    # Get target layer module
    target_module = model.model.layers[target_layer]

    for epoch in range(sae_epochs):
        random.Random(epoch).shuffle(dataset)
        batches = [
            dataset[i : i + batch_size]
            for i in range(0, len(dataset), batch_size)
        ]
        total_recon_loss = 0.0
        total_l1_loss = 0.0
        n_batches = 0

        for batch in tqdm(batches, desc=f"SAE epoch {epoch}"):
            # Prepare text
            texts = []
            for row in batch:
                if isinstance(row, dict) and "text" in row:
                    texts.append(row["text"][:2000])
                elif isinstance(row, dict) and "question" in row:
                    texts.append(row["question"][:2000])
                else:
                    texts.append(str(row)[:2000])

            tokens = tokenizer(
                texts, return_tensors="pt", max_length=MAX_SEQ_LEN,
                truncation=True, padding=True,
            ).to(device)

            # Collect activations via hook
            activation_storage = []
            handle = collect_activations_hook(target_module, activation_storage)

            with torch.no_grad():
                model(**model.prepare_inputs_for_generation(**tokens))

            handle.remove()

            if not activation_storage:
                continue

            # activation_storage[0]: (batch, seq, d_model)
            activations = activation_storage[0]
            # Flatten to (batch*seq, d_model) for SAE training
            flat_acts = activations.reshape(-1, d_model)

            # Filter out padding positions (all zeros)
            nonzero_mask = flat_acts.abs().sum(dim=-1) > 0
            flat_acts = flat_acts[nonzero_mask]

            if flat_acts.shape[0] == 0:
                continue

            # SAE forward
            sae_optimizer.zero_grad()
            x_recon, f = sae(flat_acts)

            recon_loss = (flat_acts - x_recon).pow(2).mean()
            l1_loss = f.abs().mean()
            loss = recon_loss + sae_l1_coeff * l1_loss

            loss.backward()
            sae_optimizer.step()

            total_recon_loss += recon_loss.item()
            total_l1_loss += l1_loss.item()
            n_batches += 1

        if n_batches > 0:
            print(
                f"[SAE Training] Epoch {epoch}: "
                f"recon_loss={total_recon_loss/n_batches:.6f}, "
                f"l1_loss={total_l1_loss/n_batches:.6f}"
            )

    # Clean up model to free memory
    del model
    torch.cuda.empty_cache()

    # Save SAE
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            "d_model": d_model,
            "d_sae": d_sae,
            "state_dict": sae.state_dict(),
            "target_layer": target_layer,
        }, save_path)
        print(f"[SAE Training] Saved to {save_path}")

    return sae


def load_sae(sae_path: str, device: torch.device = None) -> tuple[SparseAutoencoder, dict]:
    """Load a trained SAE from disk."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(sae_path, map_location=device, weights_only=True)
    sae = SparseAutoencoder(checkpoint["d_model"], checkpoint["d_sae"])
    sae.load_state_dict(checkpoint["state_dict"])
    sae = sae.to(device)

    meta = {
        "d_model": checkpoint["d_model"],
        "d_sae": checkpoint["d_sae"],
        "target_layer": checkpoint["target_layer"],
    }
    return sae, meta
