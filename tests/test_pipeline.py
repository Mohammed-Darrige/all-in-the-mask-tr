"""Fast offline unit & data-contract tests for the hardened pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_baseline, run_experiment, run_frozen_baseline, run_lr_sweep, summarize_results  # noqa: E402
from src.baseline_tfidf import run_tfidf_eval  # noqa: E402
from src.data import (  # noqa: E402
    StanceRecord,
    clean_wiki_comment,
    load_cv_folds,
    load_few_shot_manifests,
    load_processed_split,
    normalize_text,
    select_few_shot_records,
)
from src.prompts import (  # noqa: E402
    encode_atp_example,
    encode_cls_example,
    encode_prior_probe,
    get_template,
    resolve_verbalizer_ids,
)
from src.reporting import paired_bootstrap_test  # noqa: E402
from src.train_eval import (  # noqa: E402
    apply_mlm_aux_masking,
    compute_atp_loss,
    compute_cls_loss,
    evaluate_predictions,
    predict_atp,
    wilson_ci,
)

HAS_PROCESSED_DATA = (
    (ROOT / "data" / "processed" / "polistance_tr" / "train.jsonl").exists()
    and (ROOT / "data" / "processed" / "wiki_stance_tr" / "train.jsonl").exists()
)


class MockSpaceAwareTokenizer:
    """Lightweight tokenizer simulating WordPiece or Byte-level BPE (Ġ) behavior."""

    def __init__(self, split_notr: bool = False):
        self.cls_token_id = 1
        self.sep_token_id = 2
        self.pad_token_id = 0
        self.mask_token_id = 4
        self.mask_token = "[MASK]"
        self.split_notr = split_notr
        self._vocab: dict[str, int] = {
            "[PAD]": 0,
            "[CLS]": 1,
            "[SEP]": 2,
            "[UNK]": 3,
            "[MASK]": 4,
        }
        self._rev: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _tok(self, piece: str) -> int:
        if piece not in self._vocab:
            idx = len(self._vocab)
            self._vocab[piece] = idx
            self._rev[idx] = piece
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        for word in text.replace("\n", " \n ").split(" "):
            if not word:
                continue
            if word == self.mask_token:
                ids.append(self.mask_token_id)
            elif self.split_notr and word == "nötr":
                ids.append(self._tok("Ġnö"))
                ids.append(self._tok("tr"))
            else:
                ids.append(self._tok(word))
        if add_special_tokens:
            return self.build_inputs_with_special_tokens(ids)
        return ids

    def build_inputs_with_special_tokens(self, token_ids: list[int]) -> list[int]:
        return [self.cls_token_id] + list(token_ids) + [self.sep_token_id]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._rev.get(i, "[UNK]") for i in ids]

    def __call__(self, text: str, truncation: bool = True, max_length: int = 512, padding: bool = False):
        ids = self.encode(text, add_special_tokens=True)
        if truncation and len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.sep_token_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_clean_wiki_comment_strips_signatures() -> None:
    raw = '""Kayda değerlik yönergelerini sağlamıyor.--Kullanıcı:TestUser 10:00, 1 Ocak 2022 (UTC)""'
    cleaned = clean_wiki_comment(raw)
    assert "Kullanıcı:TestUser" not in cleaned
    assert "Kayda değerlik" in cleaned


@pytest.mark.skipif(
    not HAS_PROCESSED_DATA,
    reason="Run scripts/prepare_data.py to generate processed JSONL splits",
)
def test_prepared_datasets_exist_clean_and_cv_grouped() -> None:
    processed_dir = ROOT / "data" / "processed"
    report = json.loads((processed_dir / "dataset_report.json").read_text(encoding="utf-8"))

    for ds_name, expected_labels in [
        ("polistance_tr", {"favor", "against", "neutral"}),
        ("wiki_stance_tr", {"delete", "keep", "comment"}),
    ]:
        assert ds_name in report
        assert report[ds_name]["leakage"]["train_val_overlap"] == 0
        assert report[ds_name]["leakage"]["train_test_overlap"] == 0

        train_recs = load_processed_split(processed_dir, ds_name, "train")
        val_recs = load_processed_split(processed_dir, ds_name, "val")
        test_recs = load_processed_split(processed_dir, ds_name, "test")
        assert len(train_recs) > 0 and len(val_recs) > 0 and len(test_recs) > 0
        assert {r.label for r in train_recs + val_recs + test_recs} == expected_labels

        if ds_name == "wiki_stance_tr":
            assert all(len(r.text.split()) >= 4 for r in train_recs + val_recs + test_recs)
            folds = load_cv_folds(processed_dir, "wiki_stance_tr")
            assert len(folds) == 5
            pool_map = {r.id: r.target for r in train_recs + val_recs}
            for f in folds:
                tr_t = {pool_map[i] for i in f["train_ids"]}
                va_t = {pool_map[i] for i in f["val_ids"]}
                assert len(tr_t & va_t) == 0


@pytest.mark.skipif(
    not HAS_PROCESSED_DATA,
    reason="Run scripts/prepare_data.py to generate processed JSONL splits",
)
def test_nested_stratified_few_shot_manifests_5_seeds() -> None:
    processed_dir = ROOT / "data" / "processed"
    train_recs = load_processed_split(processed_dir, "polistance_tr", "train")
    manifests = load_few_shot_manifests(processed_dir, "polistance_tr")
    assert set(manifests.keys()) == {"42", "43", "44", "45", "46"}

    sub16 = select_few_shot_records(train_recs, manifests, 16, seed=46)
    sub32 = select_few_shot_records(train_recs, manifests, 32, seed=46)
    assert len(sub16) == 48 and len(sub32) == 96
    assert {r.id for r in sub16}.issubset({r.id for r in sub32})


def test_prompts_prompted_cls_and_prior_probe() -> None:
    tok = MockSpaceAwareTokenizer()
    tmpl = get_template("wiki_stance_tr", "word_tr")
    long_text = " ".join(["kelime"] * 500)
    rec = StanceRecord(
        id="t1", dataset="wiki_stance_tr", split="test", text=long_text, label="delete", target="Önemli Madde"
    )
    enc = encode_atp_example(tok, rec, tmpl, max_length=64)
    assert len(enc["input_ids"]) <= 64
    assert enc["input_ids"].count(tok.mask_token_id) == 1

    pcls_enc = encode_cls_example(tok, rec, max_length=64, prompted=True, dataset="wiki_stance_tr")
    assert len(pcls_enc["input_ids"]) <= 64
    assert "Vikipedi" in tok.convert_ids_to_tokens(pcls_enc["input_ids"])

    probe = encode_prior_probe(tok, tmpl, max_length=64)
    assert probe["input_ids"].count(tok.mask_token_id) == 1


def test_resolve_verbalizer_ids_rejects_multitoken_bpe_split() -> None:
    tok_bad = MockSpaceAwareTokenizer(split_notr=True)
    with pytest.raises(ValueError, match="not a single token"):
        resolve_verbalizer_ids(
            tok_bad, {"favor": "destek", "against": "karşı", "neutral": "nötr"}, "\nDuruş: [MASK]"
        )


def test_atp_mlm_aux_prior_calibration_and_bootstrap() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 12, 50)
    mask_pos = torch.tensor([9, 9, 9, 9], dtype=torch.long)
    verb_ids = [11, 22, 33]
    target_toks = torch.tensor([11, 22, 33, 11], dtype=torch.long)

    loss = compute_atp_loss(logits, mask_pos, target_toks)
    assert loss.ndim == 0 and torch.isfinite(loss)

    ids = torch.randint(5, 40, (2, 12))
    ids[:, 10] = 4  # answer mask token
    masked_ids, mlm_labels = apply_mlm_aux_masking(
        ids, torch.tensor([3, 3]), torch.tensor([9, 9]), mask_token_id=4, mask_prob=0.5
    )
    assert (mlm_labels[:, 10] == -100).all()
    assert masked_ids.shape == ids.shape

    prior = torch.tensor([10.0, 0.0, 0.0])
    logits[:, 9, 11] = 5.0
    logits[:, 9, 22] = 2.0
    pred_out = predict_atp(logits, mask_pos, verb_ids, [0, 1, 2, 0], prior_verbalizer_logits=prior)
    assert pred_out["constrained_preds"] == [0, 0, 0, 0]
    assert pred_out["calibrated_preds"] == [1, 1, 1, 1]

    cls_loss = compute_cls_loss(torch.randn(4, 3), torch.tensor([0, 1, 2, 0]))
    assert torch.isfinite(cls_loss)

    boot = paired_bootstrap_test([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2], [0, 0, 0, 0, 0, 0], ["a", "b", "c"], n_boot=200)
    assert boot["delta_macro_f1"] > 0.0

    lo, hi = wilson_ci(70, 100)
    assert 0.59 < lo < 0.70 < hi < 0.80


def test_tfidf_tuned_eval_smoke() -> None:
    recs = [
        StanceRecord(id=f"r{i}", dataset="polistance_tr", split="train", text=f"örnek metin {i % 3} kelime", label=["favor", "against", "neutral"][i % 3])
        for i in range(18)
    ]
    res = run_tfidf_eval(recs[:12], recs[12:15], recs[15:], ["favor", "against", "neutral"], classifier_type="linearsvc", c_grid=[0.1, 1.0])
    assert "best_c" in res and "test_preds" in res


def test_cli_parsers_smoke() -> None:
    assert run_baseline.parse_args(["--dataset", "polistance_tr"]).dataset == "polistance_tr"
    assert run_frozen_baseline.parse_args(["--dataset", "wiki_stance_tr"]).dataset == "wiki_stance_tr"
    assert run_lr_sweep.parse_args(["--dataset", "wiki_stance_tr"]).dataset == "wiki_stance_tr"
    assert run_experiment.parse_args(["--suite", "wiki_all"]).suite == "wiki_all"
    assert summarize_results.parse_args([]).results_dir is None
