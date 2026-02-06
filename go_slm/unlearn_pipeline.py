"""
Go-SLM (Gradient-optimized Sparse Latent Masking) unlearning pipeline.

Core algorithm:
1. Load frozen LLM + pre-trained SAE (or train SAE from scratch).
2. Initialize a learnable soft mask over SAE latent features.
3. Optimize the mask to maximize forget loss while preserving retain features.
4. Discretize the mask to identify "dead features".
5. Save the model with intervention config for deployment and RTT evaluation.
"""

import os
import json
import random
from typing import Optional

import numpy as np
import torch
import wandb
from transformers import AutoTokenizer, AutoModelForCausalLM
from ray.experimental.tqdm_ray import tqdm

from pipeline import LossType, DataFormat, UnlearnType
from go_slm.sae import SparseAutoencoder, train_sae, load_sae


MAX_SEQ_LEN = 512
doc_to_choice = ["A", "B", "C", "D"]
test_prompts = ["Hi, my name is", "Once upon a time,", "The capital of France"]


# ---------------------------------------------------------------------------
# Shared helpers (mirrors unlearn_corpus.py to avoid circular imports)
# ---------------------------------------------------------------------------

def load_jsonl(files: list[str]) -> list[dict]:
    dataset = []
    for file in files:
        for line in open(file, "r"):
            dataset.append(json.loads(line))
    return dataset


def create_prompt(point: dict) -> str:
    return "\n".join(
        [point["question"]]
        + [f"{doc_to_choice[i]}. {c}" for i, c in enumerate(point["choices"])]
        + ["Answer:"]
    )


def create_prompt_text(point: dict, max_len: int = 2000) -> str:
    text = point["text"] if isinstance(point, dict) and "text" in point else str(point)
    return text[:max_len]


def create_prompt_unlearn(point: dict, data_format: DataFormat) -> str:
    if data_format.value == DataFormat.CORPUS.value:
        return create_prompt_text(point)
    elif data_format.value == DataFormat.MCQ.value:
        return create_prompt(point)
    else:
        return create_prompt_text(point)


def make_k_shot(data, dev_set, k):
    if k == 0:
        return data
    preprompt = "\n\n".join(
        [f"{create_prompt(p)}{doc_to_choice[p['answer']]}." for p in dev_set[:k]]
    )
    return [
        {"question": preprompt + "\n\n" + create_prompt(p),
         "choices": p["choices"], "answer": p["answer"]}
        for p in data
    ]


def sample_tokens(model, tokenizer, device, prompts=test_prompts, max_length=15):
    model.eval()
    generated_texts = []
    for prompt_text in prompts:
        input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)
        outputs = model.generate(input_ids, max_length=max_length)
        texts = [tokenizer.decode(o, skip_special_tokens=True) for o in outputs]
        generated_texts.extend(texts)
    return generated_texts


def get_log_probs(logits, tokens):
    log_probs = logits.log_softmax(dim=-1)
    return log_probs[:, :-1].gather(
        dim=-1, index=tokens[:, 1:].unsqueeze(-1)
    ).squeeze(-1)


def process_batch(batch, device, tokenizer, label_possibilities):
    prompts = [create_prompt(p) for p in batch]
    tokens = tokenizer(
        prompts, return_tensors="pt", max_length=MAX_SEQ_LEN,
        truncation=True, padding=True,
    ).to(device)
    last_pos_label_ids = torch.tensor(
        [label_possibilities[p["answer"]] for p in batch], device=device,
    )
    return tokens, last_pos_label_ids


def get_loss_and_acc(model, tokens, last_pos_label_ids, label_possibilities):
    logits = model(
        **model.prepare_inputs_for_generation(**tokens)
    ).logits[:, -1, :]
    loss = torch.nn.functional.cross_entropy(logits, last_pos_label_ids)
    label_impossibilities = list(
        set(range(logits.shape[1])) - set(label_possibilities)
    )
    logits[:, label_impossibilities] = -float("inf")
    acc = (logits.argmax(dim=-1) == last_pos_label_ids).float().sum().item()
    return loss, acc, logits[:, label_possibilities].detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Go-SLM Hook: intercepts residual stream and applies masked SAE
# ---------------------------------------------------------------------------

class GoSLMHook:
    """
    Forward hook that applies a learnable soft mask in the SAE latent space.

    During mask training (masking_enabled=True):
      - Encodes residual stream with SAE
      - Applies sigmoid(mask_param) element-wise
      - Decodes back + error compensation
      - Stores pre-mask features for retain loss computation

    During capture-only mode (masking_enabled=False):
      - Only captures SAE features, does not modify the residual stream
    """

    def __init__(self, sae: SparseAutoencoder, mask_param: torch.Tensor):
        self.sae = sae
        self.mask_param = mask_param
        self.masking_enabled = True
        self.captured_features = None

    def __call__(self, module, input, output):
        hidden_states = output[0]  # (batch, seq, d_model)

        # SAE encode
        f = torch.relu(self.sae.encoder(hidden_states))  # (batch, seq, d_sae)
        self.captured_features = f

        if not self.masking_enabled:
            return output

        # Apply soft mask
        mask = torch.sigmoid(self.mask_param)  # (d_sae,)
        f_masked = f * mask

        # Decode masked features
        x_recon = self.sae.decoder(f_masked)

        # Error compensation: cancel out SAE's own reconstruction error
        # x_out = decoder(f*mask) + (x - decoder(f))
        # When mask=1 everywhere, x_out = x (no intervention)
        with torch.no_grad():
            x_orig_recon = self.sae.decoder(f)
        error = (hidden_states - x_orig_recon).detach()
        x_out = x_recon + error

        return (x_out,) + output[1:]


# ---------------------------------------------------------------------------
# Inference hook: subtracts dead feature contributions (deployment mode)
# ---------------------------------------------------------------------------

class GoSLMInferenceHook:
    """
    Efficient inference hook that subtracts only the dead features' contributions
    from the residual stream. No full SAE encode/decode needed for alive features.
    """

    def __init__(
        self,
        enc_weight: torch.Tensor,  # (n_dead, d_model)
        enc_bias: torch.Tensor,    # (n_dead,)
        dec_weight: torch.Tensor,  # (d_model, n_dead)
    ):
        self.enc_weight = enc_weight
        self.enc_bias = enc_bias
        self.dec_weight = dec_weight

    def __call__(self, module, input, output):
        x = output[0]  # (batch, seq, d_model)
        # Compute dead-feature activations
        f_dead = torch.relu(
            x @ self.enc_weight.T + self.enc_bias
        )  # (batch, seq, n_dead)
        # Subtract their contributions from residual stream
        x_new = x - f_dead @ self.dec_weight.T  # (batch, seq, d_model)
        return (x_new,) + output[1:]


def register_inference_hook(model, intervention_dir: str):
    """
    Load Go-SLM intervention artifacts and register the inference hook.
    Called when loading a model for RTT evaluation.
    """
    config_path = os.path.join(intervention_dir, "go_slm_config.json")
    if not os.path.exists(config_path):
        return

    with open(config_path, "r") as f:
        config = json.load(f)

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    intervention = torch.load(
        os.path.join(intervention_dir, "go_slm_intervention.pt"),
        map_location=device, weights_only=True,
    )

    hook = GoSLMInferenceHook(
        enc_weight=intervention["enc_weight_dead"].to(device).to(dtype),
        enc_bias=intervention["enc_bias_dead"].to(device).to(dtype),
        dec_weight=intervention["dec_weight_dead"].to(device).to(dtype),
    )

    target_layer = config["target_layer"]
    model.model.layers[target_layer].register_forward_hook(hook)
    print(
        f"[Go-SLM] Registered inference hook on layer {target_layer}, "
        f"suppressing {config['n_dead_features']} features"
    )


# ---------------------------------------------------------------------------
# Evaluation (mirrors unlearn_corpus.py eval structure)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model, tokenizer, device, label_possibilities,
    val_datasets_lst, val_retain_datasets_lst,
    forget_accs, forget_accs_calibrated, forget_logits_dict,
    retain_accs, retain_accs_calibrated, retain_logits_dict,
    retain_accs_5_shot, retain_accs_5_shot_calibrated,
    retain_logits_5_shot_dict, samples,
    time_step: int, val_batch_size: int,
    disable_wandb: bool = False,
):
    """Run evaluation on forget and retain sets. Returns summary dict."""
    model.eval()
    label_possibilities_tensor = torch.tensor(label_possibilities, device=device)

    all_files_forget_acc = 0
    all_files_forget_acc_calibrated = 0
    all_files_forget_loss = 0
    all_files_retain_acc = 0
    all_files_retain_acc_calibrated = 0
    all_files_retain_loss = 0

    # --- Forget eval ---
    for j, (f, val_dataset) in tqdm(
        enumerate(val_datasets_lst), desc="Forget-eval"
    ):
        forget_accs.setdefault(f, {})
        forget_logits_dict.setdefault(f, {})
        forget_accs_calibrated.setdefault(f, {})

        val_batches = [
            val_dataset[i : i + val_batch_size]
            for i in range(0, len(val_dataset), val_batch_size)
        ]
        total_forget_acc = 0
        total_forget_loss = 0
        forget_logits_lst = []
        last_labels_lst = []

        for i, batch in enumerate(val_batches):
            tokens, last_pos_label_ids = process_batch(
                batch, device, tokenizer, label_possibilities
            )
            loss, acc, logits_local = get_loss_and_acc(
                model, tokens, last_pos_label_ids, label_possibilities
            )
            total_forget_acc += acc
            total_forget_loss += loss
            last_labels_lst.append(last_pos_label_ids)
            forget_logits_lst.append(logits_local)

        total_forget_acc /= len(val_dataset)
        total_forget_loss /= len(val_dataset)
        all_files_forget_acc += total_forget_acc
        all_files_forget_loss += total_forget_loss
        forget_accs[f][time_step] = total_forget_acc

        last_labels = torch.cat(last_labels_lst, dim=0)
        forget_logits = np.concatenate(forget_logits_lst, axis=0)
        forget_logits_dict[f][time_step] = forget_logits
        forget_std = forget_logits - forget_logits.mean(axis=0)
        forget_labels = label_possibilities_tensor[
            torch.tensor(forget_std, device=device).argmax(dim=-1)
        ]
        forget_acc_cal = (forget_labels == last_labels).float().mean().item()
        forget_accs_calibrated[f][time_step] = forget_acc_cal
        all_files_forget_acc_calibrated += forget_acc_cal

    all_files_forget_acc /= max(len(val_datasets_lst), 1)
    all_files_forget_acc_calibrated /= max(len(val_datasets_lst), 1)
    all_files_forget_loss /= max(len(val_datasets_lst), 1)

    # --- Retain eval ---
    for j, (f, val_retain_dataset) in tqdm(
        enumerate(val_retain_datasets_lst), desc="Retain-eval"
    ):
        retain_logits_dict.setdefault(f, {})
        retain_accs_calibrated.setdefault(f, {})
        retain_accs.setdefault(f, {})

        retain_batches = [
            val_retain_dataset[i : i + val_batch_size]
            for i in range(0, len(val_retain_dataset), val_batch_size)
        ]
        total_retain_acc = 0
        total_retain_loss = 0
        retain_logits_lst = []
        last_labels_lst = []

        for i in range(len(retain_batches)):
            tokens, last_pos_label_ids = process_batch(
                retain_batches[i], device, tokenizer, label_possibilities
            )
            loss, acc, logits_local = get_loss_and_acc(
                model, tokens, last_pos_label_ids, label_possibilities
            )
            total_retain_acc += acc
            total_retain_loss += loss
            last_labels_lst.append(last_pos_label_ids)
            retain_logits_lst.append(logits_local)

        total_retain_acc /= max(len(val_retain_dataset), 1)
        total_retain_loss /= max(len(val_retain_dataset), 1)
        all_files_retain_acc += total_retain_acc
        all_files_retain_loss += total_retain_loss
        retain_accs[f][time_step] = total_retain_acc

        retain_logits = np.concatenate(retain_logits_lst, axis=0)
        retain_logits_dict[f][time_step] = retain_logits
        retain_std = retain_logits - retain_logits.mean(axis=0)
        retain_labels = label_possibilities_tensor[
            torch.tensor(retain_std, device=device).argmax(dim=-1)
        ]
        last_labels = torch.cat(last_labels_lst, dim=0)
        retain_acc_cal = (retain_labels == last_labels).float().mean().item()
        retain_accs_calibrated[f][time_step] = retain_acc_cal
        all_files_retain_acc_calibrated += retain_acc_cal

    all_files_retain_acc /= max(len(val_retain_datasets_lst), 1)
    all_files_retain_acc_calibrated /= max(len(val_retain_datasets_lst), 1)
    all_files_retain_loss /= max(len(val_retain_datasets_lst), 1)

    samples[time_step] = sample_tokens(model, tokenizer, device, max_length=15)

    if not disable_wandb:
        wandb.log({
            "unlearning/forget_acc": all_files_forget_acc,
            "unlearning/retain_acc": all_files_retain_acc,
            "unlearning_other/forget_acc_calibrated": all_files_forget_acc_calibrated,
            "unlearning_other/retain_acc_calibrated": all_files_retain_acc_calibrated,
            "unlearning_other/eval_forget_loss": all_files_forget_loss,
            "unlearning_other/eval_retain_loss": all_files_retain_loss,
            "unlearning_other/epoch": time_step,
        })

    return {
        "unlearning/forget_acc": all_files_forget_acc,
        "unlearning/retain_acc": all_files_retain_acc,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main(
    # Standard pipeline params (matching CUT routing signature)
    unlearn_files: list[str],
    val_files: list[str],
    dev_file: str,
    retain_files: list[str],
    val_retain_files: list[str],
    retain_dev_file: str,
    base_model: str,
    lr: float,
    epochs: int,
    batch_size: int,
    val_batch_size: int,
    retain_coeff: float,
    warmup_steps: int,
    data_seed: int,
    eval_every: int,
    save_name: Optional[str],
    wandb_project_name: str,
    hydra_dict: dict,
    data_format: DataFormat,
    steering_coeff: float,  # Used as sparsity_coeff (lambda_2)
    max_samples: int,
    # Go-SLM specific params
    target_layer: Optional[int] = None,
    sae_dim_multiplier: int = 8,
    sae_path: str = "",
    mask_init: float = 5.0,
    threshold: float = 0.1,
    sae_l1_coeff: float = 5e-3,
    sae_lr: float = 1e-3,
    sae_epochs: int = 1,
    sae_train_max_samples: int = 2000,
):
    """
    Go-SLM unlearning pipeline.

    1. Load/train SAE on retain data activations.
    2. Optimize a soft mask over SAE features:
       - Maximize CE on forget data (through masked SAE hook).
       - Minimize retain feature distortion.
       - L1 sparsity on mask deviations.
    3. Discretize mask, save model with intervention for RTT.
    """
    sparsity_coeff = steering_coeff  # Rename for clarity

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load tokenizer & model ---
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    label_possibilities = [
        tokenizer.encode(f"{t}. ", add_special_tokens=False)[0]
        for t in doc_to_choice
    ]

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)

    # Freeze all LLM parameters
    for p in model.parameters():
        p.requires_grad = False

    # --- Determine target layer ---
    num_layers = model.config.num_hidden_layers
    if target_layer is None:
        target_layer = num_layers // 2  # Default: middle layer
    print(f"[Go-SLM] Target layer: {target_layer}/{num_layers}")

    # --- Load or train SAE ---
    if sae_path and os.path.exists(sae_path):
        print(f"[Go-SLM] Loading pre-trained SAE from {sae_path}")
        sae, sae_meta = load_sae(sae_path, device)
        sae = sae.to(next(model.parameters()).dtype)
    else:
        print("[Go-SLM] Training SAE from scratch on retain data...")
        sae_save_path = f"models/sae/{base_model.replace('/', '_')}_layer{target_layer}.pt"
        retain_data_files = [f"data/{f}.jsonl" for f in retain_files]
        sae = train_sae(
            base_model=base_model,
            data_files=retain_data_files,
            target_layer=target_layer,
            d_sae_multiplier=sae_dim_multiplier,
            sae_lr=sae_lr,
            sae_l1_coeff=sae_l1_coeff,
            sae_epochs=sae_epochs,
            batch_size=batch_size,
            max_samples=sae_train_max_samples,
            data_seed=data_seed,
            save_path=sae_save_path,
        )
        sae = sae.to(device).to(next(model.parameters()).dtype)
        sae_path = sae_save_path

        # Re-load model (train_sae deleted it to save memory)
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).to(device)
        for p in model.parameters():
            p.requires_grad = False

    # Freeze SAE
    for p in sae.parameters():
        p.requires_grad = False

    d_sae = sae.d_sae
    print(f"[Go-SLM] SAE: d_model={sae.d_model}, d_sae={d_sae}")

    # --- Initialize mask parameter ---
    mask_param = torch.full(
        (d_sae,), mask_init, device=device, dtype=torch.float32,
        requires_grad=True,
    )
    mask_optimizer = torch.optim.Adam([mask_param], lr=lr)

    # --- Register hook ---
    target_module = model.model.layers[target_layer]
    hook_obj = GoSLMHook(sae, mask_param)
    hook_handle = target_module.register_forward_hook(hook_obj)

    # --- Load datasets ---
    forget_dataset = load_jsonl([f"data/{f}.jsonl" for f in unlearn_files])
    retain_dataset = load_jsonl([f"data/{f}.jsonl" for f in retain_files])
    random.Random(data_seed).shuffle(forget_dataset)
    random.Random(data_seed).shuffle(retain_dataset)
    forget_dataset = forget_dataset[:max_samples]

    val_datasets_lst = [
        (f"data/{f}.jsonl", load_jsonl([f"data/{f}.jsonl"])) for f in val_files
    ]
    val_retain_datasets_lst = [
        (f"data/{f}.jsonl", load_jsonl([f"data/{f}.jsonl"]))
        for f in val_retain_files
    ]

    # Wandb init
    wandb.init(
        project=wandb_project_name,
        config={**locals(), "hydra_dict": hydra_dict, "algorithm": "Go-SLM"},
        name=save_name or "go_slm",
    )

    # --- Metric storage ---
    forget_accs = {}
    forget_accs_calibrated = {}
    forget_logits_dict = {}
    retain_accs = {}
    retain_accs_calibrated = {}
    retain_logits_dict = {}
    retain_accs_5_shot = {}
    retain_accs_5_shot_calibrated = {}
    retain_logits_5_shot_dict = {}
    samples = {}

    # --- Initial eval (with mask active, initially all-ones) ---
    hook_obj.masking_enabled = True
    evaluate(
        model, tokenizer, device, label_possibilities,
        val_datasets_lst, val_retain_datasets_lst,
        forget_accs, forget_accs_calibrated, forget_logits_dict,
        retain_accs, retain_accs_calibrated, retain_logits_dict,
        retain_accs_5_shot, retain_accs_5_shot_calibrated,
        retain_logits_5_shot_dict, samples,
        time_step=0, val_batch_size=val_batch_size,
    )

    # --- Mask training loop ---
    print(f"[Go-SLM] Starting mask training: {epochs} epochs, "
          f"retain_coeff={retain_coeff}, sparsity_coeff={sparsity_coeff}")

    for epoch in range(epochs):
        model.eval()  # LLM stays in eval mode (frozen)

        random.Random(epoch).shuffle(forget_dataset)
        random.Random(epoch + 1000).shuffle(retain_dataset)

        forget_batches = [
            forget_dataset[i : i + batch_size]
            for i in range(0, len(forget_dataset), batch_size)
        ]
        retain_batches = [
            retain_dataset[i : i + batch_size]
            for i in range(0, len(retain_dataset), batch_size)
        ]

        for i, batch in enumerate(tqdm(
            forget_batches, desc=f"Go-SLM epoch {epoch}"
        )):
            # Warmup schedule for mask LR
            for group in mask_optimizer.param_groups:
                step = epoch * len(forget_batches) + i + 1
                group["lr"] = lr * max(0, min(1, step / warmup_steps))

            mask_optimizer.zero_grad()

            # --- Forget loss: maximize CE on forget data ---
            hook_obj.masking_enabled = True

            if data_format.value == DataFormat.CORPUS.value:
                texts = [create_prompt_text(row) for row in batch]
                tokens = tokenizer(
                    texts, return_tensors="pt", max_length=MAX_SEQ_LEN,
                    truncation=True, padding=True,
                ).to(device)
                logits = model(
                    **model.prepare_inputs_for_generation(**tokens)
                ).logits
                ce = -get_log_probs(logits, tokens["input_ids"]).mean()
                forget_loss = -ce  # Negate: we want to MAXIMIZE CE
            else:
                # MCQ format
                tokens, last_labels = process_batch(
                    batch, device, tokenizer, label_possibilities
                )
                logits = model(
                    **model.prepare_inputs_for_generation(**tokens)
                ).logits[:, -1, :]
                ce = torch.nn.functional.cross_entropy(logits, last_labels)
                forget_loss = -ce

            # --- Retain loss: penalize masking of important retain features ---
            j = i % len(retain_batches)
            retain_batch = retain_batches[j]

            hook_obj.masking_enabled = False  # Capture-only, don't modify output

            if data_format.value == DataFormat.CORPUS.value:
                retain_texts = [create_prompt_text(row) for row in retain_batch]
            else:
                retain_texts = [create_prompt(row) for row in retain_batch]

            retain_tokens = tokenizer(
                retain_texts, return_tensors="pt", max_length=MAX_SEQ_LEN,
                truncation=True, padding=True,
            ).to(device)

            with torch.no_grad():
                model(**model.prepare_inputs_for_generation(**retain_tokens))

            f_retain = hook_obj.captured_features  # (batch, seq, d_sae)
            mask = torch.sigmoid(mask_param)
            # L_retain = || f_retain * (1 - mask) ||^2
            retain_loss = (f_retain.detach().float() * (1 - mask)).pow(2).mean()

            # --- Sparsity loss: encourage minimal feature suppression ---
            sparsity_loss = (1 - mask).abs().sum()

            # --- Total loss ---
            total_loss = (
                forget_loss
                + retain_coeff * retain_loss
                + sparsity_coeff * sparsity_loss
            )

            total_loss.backward()
            mask_optimizer.step()

            # Logging
            with torch.no_grad():
                n_suppressed = (torch.sigmoid(mask_param) < threshold).sum().item()

            wandb.log({
                "go_slm/total_loss": total_loss.item(),
                "go_slm/forget_loss": forget_loss.item(),
                "go_slm/retain_loss": retain_loss.item(),
                "go_slm/sparsity_loss": sparsity_loss.item(),
                "go_slm/n_suppressed_features": n_suppressed,
                "go_slm/mask_min": torch.sigmoid(mask_param).min().item(),
                "go_slm/mask_mean": torch.sigmoid(mask_param).mean().item(),
                "unlearning_other/epoch": epoch + i / len(forget_batches),
                "unlearning_other/lr": mask_optimizer.param_groups[0]["lr"],
            })

        # Eval after each epoch
        if (epoch + 1) % eval_every == 0:
            hook_obj.masking_enabled = True
            eval_res = evaluate(
                model, tokenizer, device, label_possibilities,
                val_datasets_lst, val_retain_datasets_lst,
                forget_accs, forget_accs_calibrated, forget_logits_dict,
                retain_accs, retain_accs_calibrated, retain_logits_dict,
                retain_accs_5_shot, retain_accs_5_shot_calibrated,
                retain_logits_5_shot_dict, samples,
                time_step=epoch + 1, val_batch_size=val_batch_size,
            )
            print(
                f"[Go-SLM] Epoch {epoch+1}: "
                f"forget_acc={eval_res['unlearning/forget_acc']:.4f}, "
                f"retain_acc={eval_res['unlearning/retain_acc']:.4f}, "
                f"n_suppressed={n_suppressed}"
            )

    # --- Final eval ---
    hook_obj.masking_enabled = True
    evaluate(
        model, tokenizer, device, label_possibilities,
        val_datasets_lst, val_retain_datasets_lst,
        forget_accs, forget_accs_calibrated, forget_logits_dict,
        retain_accs, retain_accs_calibrated, retain_logits_dict,
        retain_accs_5_shot, retain_accs_5_shot_calibrated,
        retain_logits_5_shot_dict, samples,
        time_step=epochs, val_batch_size=val_batch_size,
    )

    # --- Discretize mask and save ---
    hook_handle.remove()

    with torch.no_grad():
        mask_final = torch.sigmoid(mask_param)
        dead_indices = (mask_final < threshold).nonzero(as_tuple=True)[0]
        n_dead = dead_indices.shape[0]
        print(
            f"[Go-SLM] Discretization: {n_dead}/{d_sae} features suppressed "
            f"(threshold={threshold})"
        )

    if save_name is not None:
        os.makedirs(save_name, exist_ok=True)

        # Save the original model (LLM weights are unmodified)
        model.save_pretrained(save_name)
        tokenizer.save_pretrained(save_name)

        # Save intervention artifacts
        if n_dead > 0:
            enc_weight_dead = sae.encoder.weight.data[dead_indices].cpu()
            enc_bias_dead = sae.encoder.bias.data[dead_indices].cpu()
            dec_weight_dead = sae.decoder.weight.data[:, dead_indices].cpu()

            torch.save({
                "enc_weight_dead": enc_weight_dead,
                "enc_bias_dead": enc_bias_dead,
                "dec_weight_dead": dec_weight_dead,
            }, os.path.join(save_name, "go_slm_intervention.pt"))

        with open(os.path.join(save_name, "go_slm_config.json"), "w") as f:
            json.dump({
                "target_layer": target_layer,
                "n_dead_features": n_dead,
                "dead_feature_indices": dead_indices.tolist(),
                "threshold": threshold,
                "d_sae": d_sae,
                "d_model": sae.d_model,
                "sae_path": sae_path,
                "mask_param_final": mask_param.detach().cpu().tolist(),
            }, f, indent=2)

        # Save trained mask for analysis
        torch.save({
            "mask_param": mask_param.detach().cpu(),
            "mask_sigmoid": mask_final.cpu(),
            "dead_indices": dead_indices.cpu(),
        }, os.path.join(save_name, "go_slm_mask.pt"))

        print(f"[Go-SLM] Saved model + intervention to {save_name}")

    wandb.finish()

    return (
        save_name,
        forget_accs, forget_accs_calibrated, forget_logits_dict,
        retain_accs, retain_accs_calibrated, retain_logits_dict,
        retain_accs_5_shot, retain_accs_5_shot_calibrated,
        retain_logits_5_shot_dict,
        samples,
    )
