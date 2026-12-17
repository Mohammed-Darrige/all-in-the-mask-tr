"""Frozen Encoder Mean-Pool Embeddings + Tuned L2 LogisticRegression Linear Probe."""

from __future__ import annotations

import gc
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel

from src.data import StanceRecord
from src.models import _load_safe_config, load_tokenizer, select_amp_dtype
from src.prompts import encode_cls_example
from src.train_eval import evaluate_predictions


@torch.no_grad()
def extract_mean_pool_embeddings(
    model_id: str,
    records: Sequence[StanceRecord],
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract L2-normalized mean-pooled hidden states from a frozen encoder."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = select_amp_dtype(device)
    use_amp = device.type == "cuda"

    tokenizer = load_tokenizer(model_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    cfg = _load_safe_config(model_id)
    model = AutoModel.from_pretrained(model_id, config=cfg).to(device)
    model.eval()

    encoded = [encode_cls_example(tokenizer, r, max_length=max_length) for r in records]
    all_vecs: list[np.ndarray] = []

    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_len = max(len(x["input_ids"]) for x in chunk)
        input_ids, attn_masks = [], []
        for x in chunk:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_len)
            attn_masks.append(x["attention_mask"] + [0] * pad_len)

        t_ids = torch.tensor(input_ids, dtype=torch.long, device=device)
        t_mask = torch.tensor(attn_masks, dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=t_ids, attention_mask=t_mask)
            hidden = out.last_hidden_state.float()

        mask_exp = t_mask.unsqueeze(-1).float()
        summed = (hidden * mask_exp).sum(dim=1)
        counts = mask_exp.sum(dim=1).clamp(min=1e-9)
        pooled = F.normalize(summed / counts, p=2, dim=-1)
        all_vecs.append(pooled.cpu().numpy())

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return np.vstack(all_vecs)


def evaluate_frozen_probe(
    x_train: np.ndarray,
    y_train: list[int],
    x_val: np.ndarray,
    y_val: list[int],
    x_test: np.ndarray,
    y_test: list[int],
    labels: list[str],
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 3.0, 10.0),
    train_topics: set[str] | None = None,
    test_topics: Sequence[str | None] | None = None,
    cv_splits: list[tuple[list[int], list[int]]] | None = None,
    x_pool: np.ndarray | None = None,
    y_pool: list[int] | None = None,
) -> dict:
    """Tune L2 C on val (or CV splits) and evaluate frozen linear probe on test."""
    best_c = float(c_grid[0])
    best_score = -1.0
    best_clf: LogisticRegression | None = None

    if cv_splits is not None and x_pool is not None and y_pool is not None:
        y_pool_arr = np.array(y_pool)
        for c_val in c_grid:
            scores = []
            for tr_idx, va_idx in cv_splits:
                clf = LogisticRegression(
                    C=float(c_val), max_iter=2000, class_weight="balanced", random_state=42
                )
                clf.fit(x_pool[tr_idx], y_pool_arr[tr_idx])
                preds = clf.predict(x_pool[va_idx]).tolist()
                scores.append(evaluate_predictions(y_pool_arr[va_idx].tolist(), preds, labels)["macro_f1"])
            mean_s = sum(scores) / max(len(scores), 1)
            if mean_s > best_score:
                best_score = mean_s
                best_c = float(c_val)
        best_clf = LogisticRegression(
            C=best_c, max_iter=2000, class_weight="balanced", random_state=42
        )
        best_clf.fit(x_train, y_train)
    else:
        for c_val in c_grid:
            clf = LogisticRegression(
                C=float(c_val), max_iter=2000, class_weight="balanced", random_state=42
            )
            clf.fit(x_train, y_train)
            preds = clf.predict(x_val).tolist()
            score = evaluate_predictions(y_val, preds, labels)["macro_f1"]
            if score > best_score:
                best_score = score
                best_c = float(c_val)
                best_clf = clf

    assert best_clf is not None
    test_pred = best_clf.predict(x_test).tolist()
    test_metrics = evaluate_predictions(
        y_test, test_pred, labels, topics=test_topics, train_topics=train_topics
    )
    return {
        "best_c": best_c,
        "selection_macro_f1": round(best_score, 4),
        "test": test_metrics,
        "test_preds": test_pred,
    }
