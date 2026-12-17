"""Backbone loaders and 4 GB VRAM / Windows-safe configuration helpers."""

from __future__ import annotations

import torch
from transformers import (
    AutoConfig,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


def select_amp_dtype(device: torch.device) -> torch.dtype:
    """Return bf16 on Ampere+ (sm_80+) when supported, fp16 on Turing/Pascal (T4/P100), fp32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_tokenizer(model_id: str):
    """Load HuggingFace tokenizer for the backbone model."""
    return AutoTokenizer.from_pretrained(model_id)


def _load_safe_config(model_id: str, num_labels: int | None = None):
    cfg = AutoConfig.from_pretrained(model_id)
    # Prevent Windows Triton / torch.compile crashes on ModernBERT
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    if num_labels is not None:
        cfg.num_labels = num_labels
    return cfg


def load_cls_model(model_id: str, num_labels: int, gradient_checkpointing: bool = False):
    """Load encoder with standard sequence classification head ([CLS])."""
    cfg = _load_safe_config(model_id, num_labels=num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, config=cfg)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model


def load_atp_model(model_id: str, gradient_checkpointing: bool = False):
    """Load encoder with its pretrained Masked Language Modeling (MLM) head for ATP."""
    cfg = _load_safe_config(model_id)
    model = AutoModelForMaskedLM.from_pretrained(model_id, config=cfg)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model
