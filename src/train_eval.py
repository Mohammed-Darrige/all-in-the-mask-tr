"""Pure PyTorch training, evaluation, step-floor scheduling, 80/20 MLM aux, prior calibration."""

from __future__ import annotations

import copy
import gc
import math
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from src.data import StanceRecord
from src.models import load_atp_model, load_cls_model, load_tokenizer, select_amp_dtype
from src.prompts import (
    encode_atp_example,
    encode_cls_example,
    encode_prior_probe,
    get_template,
    resolve_verbalizer_ids,
)


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: list[str],
    topics: Sequence[str | None] | None = None,
    train_topics: set[str] | None = None,
) -> dict[str, Any]:
    """Compute Accuracy, 95% Wilson CI, Macro-F1, per-class F1, and unseen-topic F1."""
    n = len(y_true)
    acc = float(accuracy_score(y_true, y_pred)) if n > 0 else 0.0
    correct = int(sum(1 for a, b in zip(y_true, y_pred) if a == b))
    ci_low, ci_high = wilson_ci(correct, n)

    label_indices = list(range(len(labels)))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0)
    )
    per_class = f1_score(y_true, y_pred, labels=label_indices, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()

    result: dict[str, Any] = {
        "n": n,
        "accuracy": round(acc, 4),
        "accuracy_wilson_95ci": [ci_low, ci_high],
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {lbl: round(float(score), 4) for lbl, score in zip(labels, per_class)},
        "confusion_matrix": cm,
    }

    if topics is not None and train_topics is not None:
        unseen_idx = [
            i for i, t in enumerate(topics) if t is not None and t not in train_topics
        ]
        seen_idx = [i for i, t in enumerate(topics) if t is not None and t in train_topics]
        if unseen_idx:
            ut_true = [y_true[i] for i in unseen_idx]
            ut_pred = [y_pred[i] for i in unseen_idx]
            result["unseen_topic_count"] = len(unseen_idx)
            result["unseen_topic_macro_f1"] = round(
                float(
                    f1_score(
                        ut_true, ut_pred, labels=label_indices, average="macro", zero_division=0
                    )
                ),
                4,
            )
            result["unseen_topic_accuracy"] = round(
                float(accuracy_score(ut_true, ut_pred)), 4
            )
        if seen_idx:
            st_true = [y_true[i] for i in seen_idx]
            st_pred = [y_pred[i] for i in seen_idx]
            result["seen_topic_count"] = len(seen_idx)
            result["seen_topic_macro_f1"] = round(
                float(
                    f1_score(
                        st_true, st_pred, labels=label_indices, average="macro", zero_division=0
                    )
                ),
                4,
            )
    return result


def compute_cls_loss(logits: torch.Tensor, label_ids: torch.Tensor) -> torch.Tensor:
    """Standard cross-entropy loss for [CLS] sequence classification."""
    return F.cross_entropy(logits, label_ids)


def compute_atp_loss(
    mlm_logits: torch.Tensor,
    mask_positions: torch.Tensor,
    target_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Full-vocabulary cross-entropy at the [MASK] position (Answer Token Prediction)."""
    batch_idx = torch.arange(mlm_logits.size(0), device=mlm_logits.device)
    mask_logits = mlm_logits[batch_idx, mask_positions, :]
    return F.cross_entropy(mask_logits, target_token_ids)


def apply_mlm_aux_masking(
    input_ids: torch.Tensor,
    body_starts: torch.Tensor,
    body_ends: torch.Tensor,
    mask_token_id: int,
    mask_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask random body tokens for 80/20 ATP+MLM auxiliary regularization (arXiv:2502.03793)."""
    masked_ids = input_ids.clone()
    labels = torch.full_like(input_ids, -100)
    bsz, seq_len = input_ids.shape
    rand = torch.rand((bsz, seq_len), device=input_ids.device)
    pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
    in_body = (pos >= body_starts.unsqueeze(1)) & (pos < body_ends.unsqueeze(1))
    to_mask = in_body & (rand < mask_prob) & (input_ids != mask_token_id)
    if to_mask.any():
        labels[to_mask] = input_ids[to_mask]
        masked_ids[to_mask] = mask_token_id
    return masked_ids, labels


def compute_combined_atp_mlm_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_positions: torch.Tensor,
    target_token_ids: torch.Tensor,
    body_starts: torch.Tensor,
    body_ends: torch.Tensor,
    mask_token_id: int,
    mlm_aux_weight: float = 0.2,
    mlm_mask_prob: float = 0.15,
) -> torch.Tensor:
    """Compute (1 - w) * ATP_loss + w * auxiliary_MLM_loss."""
    out_atp = model(input_ids=input_ids, attention_mask=attention_mask)
    atp_loss = compute_atp_loss(out_atp.logits, mask_positions, target_token_ids)
    if mlm_aux_weight <= 0.0:
        return atp_loss

    aux_ids, aux_labels = apply_mlm_aux_masking(
        input_ids, body_starts, body_ends, mask_token_id, mask_prob=mlm_mask_prob
    )
    if not (aux_labels != -100).any():
        return atp_loss
    out_aux = model(input_ids=aux_ids, attention_mask=attention_mask)
    aux_loss = F.cross_entropy(
        out_aux.logits.view(-1, out_aux.logits.size(-1)),
        aux_labels.view(-1),
        ignore_index=-100,
    )
    return (1.0 - mlm_aux_weight) * atp_loss + mlm_aux_weight * aux_loss


def predict_atp(
    mlm_logits: torch.Tensor,
    mask_positions: torch.Tensor,
    verbalizer_token_ids: Sequence[int],
    true_label_ids: Sequence[int] | None = None,
    prior_verbalizer_logits: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute constrained, optional prior-calibrated, and unconstrained ATP predictions."""
    batch_idx = torch.arange(mlm_logits.size(0), device=mlm_logits.device)
    mask_logits = mlm_logits[batch_idx, mask_positions, :]

    verb_tensor = torch.tensor(verbalizer_token_ids, device=mask_logits.device, dtype=torch.long)
    constrained_logits = mask_logits.index_select(dim=1, index=verb_tensor)
    constrained_preds = constrained_logits.argmax(dim=-1).cpu().tolist()

    unconstrained_tok_ids = mask_logits.argmax(dim=-1).cpu().tolist()
    verb_set = set(int(x) for x in verbalizer_token_ids)
    in_vocab_hits = sum(1 for tid in unconstrained_tok_ids if tid in verb_set)

    out: dict[str, Any] = {
        "constrained_preds": constrained_preds,
        "unconstrained_token_ids": unconstrained_tok_ids,
        "in_verbalizer_hits": in_vocab_hits,
    }
    if prior_verbalizer_logits is not None:
        cal_logits = constrained_logits - prior_verbalizer_logits.to(constrained_logits.device).unsqueeze(0)
        out["calibrated_preds"] = cal_logits.argmax(dim=-1).cpu().tolist()

    if true_label_ids is not None:
        exact_hits = sum(
            1
            for pred_tid, lbl_idx in zip(unconstrained_tok_ids, true_label_ids)
            if pred_tid == int(verbalizer_token_ids[lbl_idx])
        )
        out["unconstrained_exact_hits"] = exact_hits
    return out


class EncodedStanceDataset(Dataset):
    """In-memory encoded examples for PyTorch DataLoader."""

    def __init__(self, items: list[dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def make_collate_fn(pad_token_id: int, is_atp: bool):
    """Dynamic batch padding collate function."""

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attn_masks, label_ids = [], [], []
        mask_positions, target_token_ids = [], []
        body_starts, body_ends = [], []

        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attn_masks.append(x["attention_mask"] + [0] * pad_len)
            label_ids.append(x["label_id"])
            if is_atp:
                mask_positions.append(x["mask_pos"])
                target_token_ids.append(x["target_token_id"])
                body_starts.append(x.get("body_start", 1))
                body_ends.append(x.get("body_end", 1))

        out: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "label_id": torch.tensor(label_ids, dtype=torch.long),
        }
        if is_atp:
            out["mask_pos"] = torch.tensor(mask_positions, dtype=torch.long)
            out["target_token_id"] = torch.tensor(target_token_ids, dtype=torch.long)
            out["body_start"] = torch.tensor(body_starts, dtype=torch.long)
            out["body_end"] = torch.tensor(body_ends, dtype=torch.long)
        return out

    return _collate


def _encode_split(
    records: Sequence[StanceRecord],
    tokenizer: Any,
    labels: list[str],
    method: str,
    dataset_name: str,
    verbalizer_mode: str | None,
    verbalizer_ids: dict[str, int] | None,
    max_length: int,
) -> list[dict[str, Any]]:
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    template = get_template(dataset_name, verbalizer_mode) if method == "atp" and verbalizer_mode else None
    encoded: list[dict[str, Any]] = []
    for rec in records:
        lbl_idx = label_to_id[rec.label]
        if method == "atp":
            assert template is not None and verbalizer_ids is not None
            item = encode_atp_example(tokenizer, rec, template, max_length=max_length)
            item["target_token_id"] = verbalizer_ids[rec.label]
        elif method == "prompted_cls":
            item = encode_cls_example(
                tokenizer, rec, max_length=max_length, prompted=True, dataset=dataset_name
            )
        else:
            item = encode_cls_example(tokenizer, rec, max_length=max_length, prompted=False)
        item["label_id"] = lbl_idx
        encoded.append(item)
    return encoded


@torch.no_grad()
def _compute_prior_verbalizer_logits(
    model: torch.nn.Module,
    tokenizer: Any,
    template: Any,
    max_length: int,
    verbalizer_token_ids: list[int],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[torch.Tensor, list[float]]:
    probe = encode_prior_probe(tokenizer, template, max_length=max_length)
    t_ids = torch.tensor([probe["input_ids"]], dtype=torch.long, device=device)
    t_mask = torch.tensor([probe["attention_mask"]], dtype=torch.long, device=device)
    use_amp = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = model(input_ids=t_ids, attention_mask=t_mask)
    mask_logits = out.logits[0, probe["mask_pos"], :].float()
    verb_t = torch.tensor(verbalizer_token_ids, device=device, dtype=torch.long)
    verb_logits = mask_logits.index_select(0, verb_t)
    probs = F.softmax(verb_logits, dim=-1).cpu().tolist()
    return verb_logits.detach().cpu(), [round(float(p), 4) for p in probs]


@torch.no_grad()
def _evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    method: str,
    labels: list[str],
    verbalizer_token_ids: list[int] | None = None,
    topics: Sequence[str | None] | None = None,
    train_topics: set[str] | None = None,
    prior_verbalizer_logits: torch.Tensor | None = None,
    return_preds: bool = False,
) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_pred_cal: list[int] = []
    in_verb_hits = 0
    exact_hits = 0
    use_amp = device.type == "cuda"

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        lbls = batch["label_id"].tolist()
        y_true.extend(lbls)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        if method == "atp":
            assert verbalizer_token_ids is not None
            mask_pos = batch["mask_pos"].to(device)
            res = predict_atp(
                outputs.logits,
                mask_pos,
                verbalizer_token_ids,
                lbls,
                prior_verbalizer_logits=prior_verbalizer_logits,
            )
            y_pred.extend(res["constrained_preds"])
            if "calibrated_preds" in res:
                y_pred_cal.extend(res["calibrated_preds"])
            in_verb_hits += res["in_verbalizer_hits"]
            exact_hits += res["unconstrained_exact_hits"]
        else:
            preds = outputs.logits.argmax(dim=-1).cpu().tolist()
            y_pred.extend(preds)

    metrics = evaluate_predictions(y_true, y_pred, labels, topics=topics, train_topics=train_topics)
    if method == "atp" and len(y_true) > 0:
        metrics["unconstrained_exact_match_acc"] = round(exact_hits / len(y_true), 4)
        metrics["in_verbalizer_rate"] = round(in_verb_hits / len(y_true), 4)
        if y_pred_cal:
            cal_m = evaluate_predictions(y_true, y_pred_cal, labels, topics=topics, train_topics=train_topics)
            metrics["calibrated_macro_f1"] = cal_m["macro_f1"]
            metrics["calibrated_accuracy"] = cal_m["accuracy"]
    if return_preds:
        metrics["preds"] = y_pred
    return metrics


def run_single_experiment(
    dataset_name: str,
    model_id: str,
    method: str,
    verbalizer_mode: str | None,
    verbalizer_map: dict[str, str] | None,
    train_records: Sequence[StanceRecord],
    val_records: Sequence[StanceRecord],
    test_records: Sequence[StanceRecord],
    labels: list[str],
    k_label: str,
    seed: int,
    max_length: int,
    batch_size: int,
    grad_accum_steps: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    max_grad_norm: float,
    epochs: int,
    patience: int,
    min_few_shot_steps: int = 120,
    max_few_shot_epochs: int = 25,
    few_shot_batch_size: int = 4,
    mlm_aux_weight: float = 0.0,
    mlm_mask_prob: float = 0.15,
    gradient_checkpointing: bool = False,
    num_workers: int = 0,
    evaluate_test: bool = True,
) -> dict[str, Any]:
    """Train and evaluate a single run with fair step-floor scheduling and optional 80/20 MLM aux."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = select_amp_dtype(device)
    use_amp = device.type == "cuda"
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    # Enforce fair step-floor in low-resource few-shot regimes (k <= 32)
    eff_batch_size = batch_size
    eff_accum = grad_accum_steps
    is_low_k = str(k_label) != "full" and int(k_label) <= 32
    if is_low_k:
        eff_batch_size = min(batch_size, few_shot_batch_size)
        eff_accum = 1

    tokenizer = load_tokenizer(model_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    mask_token_id = getattr(tokenizer, "mask_token_id", None)

    template = None
    verbalizer_ids: dict[str, int] | None = None
    verbalizer_token_list: list[int] | None = None
    if method == "atp":
        if not verbalizer_mode or not verbalizer_map:
            raise ValueError("ATP method requires verbalizer_mode and verbalizer_map")
        template = get_template(dataset_name, verbalizer_mode)
        verbalizer_ids = resolve_verbalizer_ids(
            tokenizer, verbalizer_map, suffix_template=template.suffix_template
        )
        verbalizer_token_list = [verbalizer_ids[lbl] for lbl in labels]
        model = load_atp_model(model_id, gradient_checkpointing=gradient_checkpointing)
    elif method in ("cls", "prompted_cls"):
        model = load_cls_model(
            model_id, num_labels=len(labels), gradient_checkpointing=gradient_checkpointing
        )
    else:
        raise ValueError(f"Unsupported method: {method}")

    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_enc = _encode_split(
        train_records, tokenizer, labels, method, dataset_name, verbalizer_mode, verbalizer_ids, max_length
    )
    val_enc = _encode_split(
        val_records, tokenizer, labels, method, dataset_name, verbalizer_mode, verbalizer_ids, max_length
    )
    test_enc = (
        _encode_split(
            test_records, tokenizer, labels, method, dataset_name, verbalizer_mode, verbalizer_ids, max_length
        )
        if evaluate_test
        else []
    )

    collate = make_collate_fn(pad_id, is_atp=(method == "atp"))
    train_loader = DataLoader(
        EncodedStanceDataset(train_enc),
        batch_size=eff_batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=num_workers,
    )
    eval_bs = max(eff_batch_size * 2, 8)
    val_loader = DataLoader(
        EncodedStanceDataset(val_enc), batch_size=eval_bs, shuffle=False, collate_fn=collate
    )
    test_loader = (
        DataLoader(EncodedStanceDataset(test_enc), batch_size=eval_bs, shuffle=False, collate_fn=collate)
        if evaluate_test
        else None
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, eff_accum)))
    eff_epochs = epochs
    if str(k_label) != "full":
        needed_epochs = math.ceil(min_few_shot_steps / steps_per_epoch)
        eff_epochs = min(max_few_shot_epochs, max(epochs, needed_epochs))
    total_steps = steps_per_epoch * eff_epochs

    train_topics = {r.target for r in train_records if r.target}
    val_topics = [r.target for r in val_records] if any(r.target for r in val_records) else None
    test_topics = [r.target for r in test_records] if any(r.target for r in test_records) else None

    zero_shot_test = None
    prior_probs_init = None
    prior_logits_init = None
    if method == "atp" and evaluate_test and test_loader is not None:
        assert template is not None and verbalizer_token_list is not None
        prior_logits_init, prior_probs_init = _compute_prior_verbalizer_logits(
            model, tokenizer, template, max_length, verbalizer_token_list, device, amp_dtype
        )
        zero_shot_test = _evaluate_loader(
            model, test_loader, device, amp_dtype, method, labels,
            verbalizer_token_ids=verbalizer_token_list,
            topics=test_topics,
            train_topics=train_topics,
            prior_verbalizer_logits=prior_logits_init,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for epoch in range(1, eff_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = len(train_loader)

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if method == "atp":
                    if mlm_aux_weight > 0.0 and mask_token_id is not None:
                        loss = compute_combined_atp_mlm_loss(
                            model,
                            input_ids,
                            attention_mask,
                            batch["mask_pos"].to(device),
                            batch["target_token_id"].to(device),
                            batch["body_start"].to(device),
                            batch["body_end"].to(device),
                            mask_token_id=int(mask_token_id),
                            mlm_aux_weight=mlm_aux_weight,
                            mlm_mask_prob=mlm_mask_prob,
                        )
                    else:
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                        loss = compute_atp_loss(
                            outputs.logits,
                            batch["mask_pos"].to(device),
                            batch["target_token_id"].to(device),
                        )
                else:
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = compute_cls_loss(outputs.logits, batch["label_id"].to(device))
                scaled_loss = loss / eff_accum

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            running_loss += float(loss.detach().cpu())

            if step % eff_accum == 0 or step == n_batches:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_metrics = _evaluate_loader(
            model, val_loader, device, amp_dtype, method, labels,
            verbalizer_token_ids=verbalizer_token_list, topics=val_topics, train_topics=train_topics,
        )
        avg_loss = round(running_loss / max(n_batches, 1), 4)
        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    best_val_metrics = _evaluate_loader(
        model, val_loader, device, amp_dtype, method, labels,
        verbalizer_token_ids=verbalizer_token_list, topics=val_topics, train_topics=train_topics,
    )

    test_metrics = None
    test_preds = None
    if evaluate_test and test_loader is not None:
        prior_post = None
        if method == "atp":
            assert template is not None and verbalizer_token_list is not None
            prior_post, _ = _compute_prior_verbalizer_logits(
                model, tokenizer, template, max_length, verbalizer_token_list, device, amp_dtype
            )
        raw_test = _evaluate_loader(
            model, test_loader, device, amp_dtype, method, labels,
            verbalizer_token_ids=verbalizer_token_list,
            topics=test_topics,
            train_topics=train_topics,
            prior_verbalizer_logits=prior_post,
            return_preds=True,
        )
        test_preds = raw_test.pop("preds")
        test_metrics = raw_test

    elapsed_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )

    del model, optimizer, scheduler, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "dataset": dataset_name,
        "model_id": model_id,
        "method": method,
        "verbalizer_mode": verbalizer_mode if method == "atp" else method,
        "verbalizer_map": verbalizer_map if method == "atp" else None,
        "verbalizer_token_ids": verbalizer_ids,
        "mlm_aux_weight": mlm_aux_weight if method == "atp" else 0.0,
        "k": str(k_label),
        "train_count": len(train_records),
        "seed": seed,
        "lr": lr,
        "effective_batch_size": eff_batch_size * eff_accum,
        "effective_epochs": eff_epochs,
        "total_optimizer_steps": total_steps,
        "best_epoch": best_epoch,
        "amp_dtype": str(amp_dtype),
        "elapsed_sec": elapsed_sec,
        "peak_vram_mb": peak_vram_mb,
        "zero_shot_prior_probs": (
            {lbl: p for lbl, p in zip(labels, prior_probs_init)} if prior_probs_init else None
        ),
        "zero_shot_test": zero_shot_test,
        "val": best_val_metrics,
        "test": test_metrics,
        "test_preds": test_preds,
        "history": history,
    }
