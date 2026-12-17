"""Cloze templates, single-token verbalizer validation, prior probes, and [MASK]-safe encoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.data import StanceRecord


@dataclass(frozen=True)
class PromptTemplate:
    """Template parts surrounding the example text for ATP prompting."""

    dataset: str
    verbalizer_mode: str
    prefix_template: str
    suffix_template: str

    def render_prefix(self, record: StanceRecord) -> str:
        target = record.target or ""
        return self.prefix_template.format(target=target)

    def render_suffix(self, mask_token: str) -> str:
        return self.suffix_template.replace("[MASK]", mask_token)


TEMPLATES: dict[tuple[str, str], PromptTemplate] = {
    ("polistance_tr", "letter"): PromptTemplate(
        dataset="polistance_tr",
        verbalizer_mode="letter",
        prefix_template=(
            "Aşağıdaki metnin duruşunu sınıflandır. "
            "Seçenekler: A (Destek), B (Karşı), C (Nötr).\nMetin: "
        ),
        suffix_template="\nDuruş: [MASK]",
    ),
    ("polistance_tr", "word_tr"): PromptTemplate(
        dataset="polistance_tr",
        verbalizer_mode="word_tr",
        prefix_template=(
            "Aşağıdaki metnin duruşunu tek kelimeyle yaz "
            "(destek, karşı veya nötr).\nMetin: "
        ),
        suffix_template="\nDuruş: [MASK]",
    ),
    ("polistance_tr", "word_tr_tabibert"): PromptTemplate(
        dataset="polistance_tr",
        verbalizer_mode="word_tr_tabibert",
        prefix_template=(
            "Aşağıdaki metnin duruşunu tek kelimeyle yaz "
            "(evet, hayır veya orta).\nMetin: "
        ),
        suffix_template="\nDuruş: [MASK]",
    ),
    ("wiki_stance_tr", "letter"): PromptTemplate(
        dataset="wiki_stance_tr",
        verbalizer_mode="letter",
        prefix_template=(
            "Konu: {target}\n"
            "Seçenekler: A (Silinsin), B (Kalsın), C (Yorum).\nYorum: "
        ),
        suffix_template="\nKarar: [MASK]",
    ),
    ("wiki_stance_tr", "word_tr"): PromptTemplate(
        dataset="wiki_stance_tr",
        verbalizer_mode="word_tr",
        prefix_template=(
            "Konu: {target}\n"
            "Vikipedi tartışmasındaki kararı tek kelimeyle yaz "
            "(sil, kal veya yorum).\nYorum: "
        ),
        suffix_template="\nKarar: [MASK]",
    ),
}


def get_template(dataset: str, verbalizer_mode: str) -> PromptTemplate:
    """Return the PromptTemplate for (dataset, verbalizer_mode)."""
    key = (dataset, verbalizer_mode)
    if key not in TEMPLATES:
        raise KeyError(f"Unknown template combination: {key}")
    return TEMPLATES[key]


def format_cls_input(record: StanceRecord) -> str:
    """Format input text for standard [CLS] sequence classification with target parity."""
    if record.target:
        return f"Konu: {record.target}\nYorum: {record.text}"
    return record.text


def format_prompted_cls_prefix(record: StanceRecord, dataset: str) -> str:
    """Return the exact instruction prefix used in ATP (without [MASK]) for input-parity CLS."""
    tmpl = get_template(dataset, "word_tr")
    return tmpl.render_prefix(record)


def resolve_verbalizer_ids(
    tokenizer: Any,
    verbalizer_map: dict[str, str],
    suffix_template: str = "\nDuruş: [MASK]",
) -> dict[str, int]:
    """Validate that each verbalizer word maps to exactly ONE token in prompt context."""
    if "[MASK]" not in suffix_template:
        raise ValueError("suffix_template must contain '[MASK]'")

    before_mask = suffix_template.split("[MASK]", 1)[0]
    probe_prefix = before_mask.splitlines()[-1] if "\n" in before_mask else before_mask
    prefix_ids = tokenizer.encode(probe_prefix, add_special_tokens=False)

    resolved: dict[str, int] = {}
    for label, word in verbalizer_map.items():
        full_ids = tokenizer.encode(probe_prefix + word, add_special_tokens=False)
        if full_ids[: len(prefix_ids)] == prefix_ids:
            answer_ids = full_ids[len(prefix_ids) :]
        else:
            trimmed_prefix = probe_prefix.rstrip(" ")
            trailing_spaces = probe_prefix[len(trimmed_prefix) :]
            trimmed_ids = tokenizer.encode(trimmed_prefix, add_special_tokens=False)
            full_ids = tokenizer.encode(
                trimmed_prefix + trailing_spaces + word, add_special_tokens=False
            )
            answer_ids = (
                full_ids[len(trimmed_ids) :]
                if full_ids[: len(trimmed_ids)] == trimmed_ids
                else tokenizer.encode(trailing_spaces + word, add_special_tokens=False)
            )

        if len(answer_ids) != 1:
            tokens = tokenizer.convert_ids_to_tokens(answer_ids)
            raise ValueError(
                f"Verbalizer '{word}' for label '{label}' is not a single token in context "
                f"{probe_prefix!r}: got {len(answer_ids)} tokens {tokens}."
            )
        resolved[label] = int(answer_ids[0])

    if len(set(resolved.values())) != len(resolved):
        raise ValueError(f"Duplicate token IDs in verbalizer mapping: {resolved}")
    return resolved


def _special_token_bounds(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Return [CLS]/[BOS] prefix and [SEP]/[EOS] suffix IDs compatible with Transformers 5.x."""
    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        empty = tokenizer.build_inputs_with_special_tokens([])
        if len(empty) == 2:
            return [empty[0]], [empty[1]]
    cls_id = getattr(tokenizer, "cls_token_id", None)
    if cls_id is None:
        cls_id = getattr(tokenizer, "bos_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if sep_id is None:
        sep_id = getattr(tokenizer, "eos_token_id", None)
    prefix = [int(cls_id)] if cls_id is not None else []
    suffix = [int(sep_id)] if sep_id is not None else []
    return prefix, suffix


def _wrap_special_tokens(tokenizer: Any, token_ids: list[int]) -> list[int]:
    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        return tokenizer.build_inputs_with_special_tokens(token_ids)
    pre, suf = _special_token_bounds(tokenizer)
    return pre + list(token_ids) + suf


def encode_atp_example(
    tokenizer: Any,
    record: StanceRecord,
    template: PromptTemplate,
    max_length: int,
) -> dict[str, Any]:
    """Encode an example for ATP while protecting prefix (target) and suffix ([MASK])."""
    mask_token = getattr(tokenizer, "mask_token", "[MASK]")
    mask_token_id = tokenizer.mask_token_id
    if mask_token_id is None:
        raise ValueError("Tokenizer does not define mask_token_id")

    prefix_ids = tokenizer.encode(template.render_prefix(record), add_special_tokens=False)
    suffix_ids = tokenizer.encode(template.render_suffix(mask_token), add_special_tokens=False)
    text_ids = tokenizer.encode(record.text, add_special_tokens=False)

    pre_spec, suf_spec = _special_token_bounds(tokenizer)
    special_overhead = len(pre_spec) + len(suf_spec)
    text_budget = max_length - len(prefix_ids) - len(suffix_ids) - special_overhead
    if text_budget < 1:
        raise ValueError(
            f"max_length={max_length} too small for prompt overhead "
            f"({len(prefix_ids) + len(suffix_ids) + special_overhead} tokens)."
        )

    truncated_text_ids = text_ids[:text_budget]
    combined = prefix_ids + truncated_text_ids + suffix_ids
    input_ids = _wrap_special_tokens(tokenizer, combined)

    mask_positions = [i for i, tid in enumerate(input_ids) if tid == mask_token_id]
    if len(mask_positions) != 1:
        raise AssertionError(
            f"Expected exactly 1 mask_token_id ({mask_token_id}), found {len(mask_positions)}"
        )

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "mask_pos": mask_positions[0],
        "body_start": len(pre_spec) + len(prefix_ids),
        "body_end": len(pre_spec) + len(prefix_ids) + len(truncated_text_ids),
    }


def encode_prior_probe(
    tokenizer: Any,
    template: PromptTemplate,
    max_length: int,
) -> dict[str, Any]:
    """Encode a content-free neutral probe for Contextual Prior Calibration."""
    dummy_rec = StanceRecord(
        id="prior_probe",
        dataset=template.dataset,
        split="probe",
        text=".",
        label="neutral",
        target="Konu" if template.dataset == "wiki_stance_tr" else None,
    )
    return encode_atp_example(tokenizer, dummy_rec, template, max_length=max_length)


def encode_cls_example(
    tokenizer: Any,
    record: StanceRecord,
    max_length: int,
    prompted: bool = False,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Encode an example for [CLS] classification, preserving target/instruction prefix."""
    if prompted:
        ds = dataset or record.dataset
        prefix = format_prompted_cls_prefix(record, ds)
    elif record.target:
        prefix = f"Konu: {record.target}\nYorum: "
    else:
        enc = tokenizer(
            record.text,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    text_ids = tokenizer.encode(record.text, add_special_tokens=False)
    pre_spec, suf_spec = _special_token_bounds(tokenizer)
    special_overhead = len(pre_spec) + len(suf_spec)
    text_budget = max_length - len(prefix_ids) - special_overhead
    if text_budget < 1:
        raise ValueError(f"max_length={max_length} too small for prefix.")
    input_ids = _wrap_special_tokens(tokenizer, prefix_ids + text_ids[:text_budget])
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}
