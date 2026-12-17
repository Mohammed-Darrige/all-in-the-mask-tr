"""Data adapters, Wikipedia cleanup, leakage audits, topic-grouped CV, and nested few-shot sampling."""

from __future__ import annotations

import csv
import json
import random
import re
import statistics
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from sklearn.model_selection import StratifiedGroupKFold


@dataclass(frozen=True)
class StanceRecord:
    """Canonical representation of a single stance classification example."""

    id: str
    dataset: str
    split: str
    text: str
    label: str
    target: str | None = None
    raw_label: str | None = None


_WHITESPACE_RE = re.compile(r"\s+")
_WIKI_SIG_RE = re.compile(
    r"--\s*(?:Kullanıcı|User|Üye|\[[^\]]+\])[^\n]*$",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Collapse repeated whitespace and strip redundant outer quotes."""
    cleaned = text.strip()
    if len(cleaned) >= 2 and cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1].strip()
    cleaned = cleaned.replace('""', '"')
    return _WHITESPACE_RE.sub(" ", cleaned)


def clean_wiki_comment(text: str) -> str:
    """Strip trailing Wikipedia user signatures and normalize whitespace."""
    cleaned = normalize_text(text)
    cleaned = _WIKI_SIG_RE.sub("", cleaned).strip()
    # Remove orphan trailing '--' left after signature stripping
    if cleaned.endswith("--"):
        cleaned = cleaned[:-2].strip()
    return _WHITESPACE_RE.sub(" ", cleaned)


def _download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def download_polistance_tr(
    raw_dir: Path, source_urls: dict[str, str], force: bool = False
) -> dict[str, Path]:
    """Download PoliStance-TR CSV splits to raw_dir/polistance_tr/."""
    out_dir = raw_dir / "polistance_tr"
    paths: dict[str, Path] = {}
    for split, url in source_urls.items():
        paths[split] = _download_file(url, out_dir / f"stance_{split}.csv", force=force)
    return paths


def download_wiki_stance_tr(
    raw_dir: Path, source_urls: dict[str, str], force: bool = False
) -> dict[str, Path]:
    """Download Wiki-Stance Turkish TSV splits to raw_dir/wiki_stance_tr/."""
    out_dir = raw_dir / "wiki_stance_tr"
    paths: dict[str, Path] = {}
    for split, url in source_urls.items():
        paths[split] = _download_file(url, out_dir / f"tr-{split}.tsv", force=force)
    return paths


def load_polistance_tr(
    split_paths: dict[str, Path], label_map: dict[str, str]
) -> tuple[dict[str, list[StanceRecord]], dict[str, int]]:
    """Parse PoliStance-TR CSV files into canonical StanceRecord lists."""
    splits: dict[str, list[StanceRecord]] = {}
    dropped = {"empty_text": 0, "unmapped_label": 0}
    for split, path in split_paths.items():
        records: list[StanceRecord] = []
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                text = normalize_text(row.get("text", ""))
                raw_label = (row.get("labels") or "").strip()
                if not text:
                    dropped["empty_text"] += 1
                    continue
                canonical = label_map.get(raw_label)
                if canonical is None:
                    dropped["unmapped_label"] += 1
                    continue
                records.append(
                    StanceRecord(
                        id=f"polistance_tr_{split}_{idx}",
                        dataset="polistance_tr",
                        split=split,
                        text=text,
                        label=canonical,
                        target=None,
                        raw_label=raw_label,
                    )
                )
        splits[split] = records
    return splits, dropped


def load_wiki_stance_tr(
    split_paths: dict[str, Path],
    keep_labels: Iterable[str],
    drop_labels: Iterable[str] = ("merge",),
    min_words: int = 4,
) -> tuple[dict[str, list[StanceRecord]], dict[str, int]]:
    """Parse Wiki-Stance Turkish TSV files, strip signatures, and drop <min_words junk."""
    keep_set = set(keep_labels)
    drop_set = set(drop_labels)
    splits: dict[str, list[StanceRecord]] = {}
    dropped = {
        "empty_text": 0,
        "too_short_junk": 0,
        "dropped_class_merge": 0,
        "unexpected_label": 0,
    }
    for split, path in split_paths.items():
        records: list[StanceRecord] = []
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for idx, row in enumerate(reader):
                raw_label = (row.get("en_label") or "").strip()
                if raw_label in drop_set:
                    dropped["dropped_class_merge"] += 1
                    continue
                if raw_label not in keep_set:
                    dropped["unexpected_label"] += 1
                    continue
                comment = clean_wiki_comment(row.get("comment") or "")
                topic = normalize_text(row.get("topic") or "")
                if not comment:
                    dropped["empty_text"] += 1
                    continue
                if len(comment.split()) < min_words:
                    dropped["too_short_junk"] += 1
                    continue
                row_idx = (row.get("index") or str(idx)).strip()
                records.append(
                    StanceRecord(
                        id=f"wiki_stance_tr_{split}_{row_idx}_{idx}",
                        dataset="wiki_stance_tr",
                        split=split,
                        text=comment,
                        label=raw_label,
                        target=topic or None,
                        raw_label=raw_label,
                    )
                )
        splits[split] = records
    return splits, dropped


def _norm_key(record: StanceRecord) -> tuple[str, str]:
    return (record.text.casefold(), (record.target or "").casefold())


def deduplicate_against_eval(
    splits: dict[str, list[StanceRecord]],
) -> tuple[dict[str, list[StanceRecord]], dict[str, int]]:
    """Remove train rows whose normalized (text, target) also appears in val or test."""
    eval_keys = {_norm_key(r) for sp in ("val", "test") for r in splits.get(sp, [])}
    seen_train: set[tuple[str, str]] = set()
    clean_train: list[StanceRecord] = []
    removed_eval_overlap = 0
    removed_train_dups = 0

    for rec in splits.get("train", []):
        k = _norm_key(rec)
        if k in eval_keys:
            removed_eval_overlap += 1
            continue
        if k in seen_train:
            removed_train_dups += 1
            continue
        seen_train.add(k)
        clean_train.append(rec)

    new_splits = dict(splits)
    new_splits["train"] = clean_train
    return new_splits, {
        "removed_train_eval_overlap": removed_eval_overlap,
        "removed_train_internal_dups": removed_train_dups,
    }


def _length_stats(records: list[StanceRecord]) -> dict[str, float]:
    if not records:
        return {"min": 0, "median": 0, "mean": 0.0, "p95": 0, "max": 0}
    lengths = sorted(len(r.text.split()) for r in records)
    p95_idx = min(len(lengths) - 1, int(0.95 * (len(lengths) - 1)))
    return {
        "min": int(lengths[0]),
        "median": float(statistics.median(lengths)),
        "mean": round(float(statistics.mean(lengths)), 2),
        "p95": int(lengths[p95_idx]),
        "max": int(lengths[-1]),
    }


def audit_splits(splits: dict[str, list[StanceRecord]]) -> dict:
    """Compute class distribution, length stats, leakage, and unseen-topic coverage."""
    report: dict = {"splits": {}, "leakage": {}, "targets": {}}
    split_keys: dict[str, set[tuple[str, str]]] = {}

    for split, recs in splits.items():
        split_keys[split] = {_norm_key(r) for r in recs}
        report["splits"][split] = {
            "count": len(recs),
            "label_counts": dict(Counter(r.label for r in recs)),
            "word_length": _length_stats(recs),
        }

    train_k = split_keys.get("train", set())
    val_k = split_keys.get("val", set())
    test_k = split_keys.get("test", set())
    report["leakage"] = {
        "train_val_overlap": len(train_k & val_k),
        "train_test_overlap": len(train_k & test_k),
        "val_test_overlap": len(val_k & test_k),
    }

    has_targets = any(r.target for recs in splits.values() for r in recs)
    if has_targets:
        train_topics = {r.target for r in splits.get("train", []) if r.target}
        val_topics = {r.target for r in splits.get("val", []) if r.target}
        test_recs = splits.get("test", [])
        test_topics = {r.target for r in test_recs if r.target}
        unseen_test_recs = [r for r in test_recs if r.target and r.target not in train_topics]
        report["targets"] = {
            "unique_train_topics": len(train_topics),
            "unique_val_topics": len(val_topics),
            "unique_test_topics": len(test_topics),
            "test_unseen_topic_records": len(unseen_test_recs),
            "test_unseen_topic_ratio": round(
                len(unseen_test_recs) / max(len(test_recs), 1), 4
            ),
        }
    return report


def build_topic_group_folds(
    train_records: list[StanceRecord],
    val_records: list[StanceRecord],
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, list[str]]]:
    """Build StratifiedGroupKFold splits on train+val grouped by topic (test stays untouched)."""
    pool = list(train_records) + list(val_records)
    y = [r.label for r in pool]
    groups = [r.target or r.id for r in pool]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[dict[str, list[str]]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(pool, y, groups)):
        folds.append(
            {
                "fold": fold_idx,
                "train_ids": [pool[i].id for i in tr_idx],
                "val_ids": [pool[i].id for i in va_idx],
            }
        )
    return folds


def build_few_shot_manifests(
    train_records: list[StanceRecord],
    labels: list[str],
    ks: list[int],
    seeds: list[int],
) -> dict[str, dict[str, list[str]]]:
    """Build deterministic, nested stratified few-shot ID manifests per seed and k."""
    by_label: dict[str, list[str]] = {lbl: [] for lbl in labels}
    for rec in train_records:
        if rec.label in by_label:
            by_label[rec.label].append(rec.id)

    sorted_ks = sorted(ks)
    manifests: dict[str, dict[str, list[str]]] = {}
    for seed in seeds:
        rng = random.Random(seed)
        shuffled_by_label: dict[str, list[str]] = {}
        for lbl in labels:
            ids = list(by_label[lbl])
            rng.shuffle(ids)
            shuffled_by_label[lbl] = ids

        seed_map: dict[str, list[str]] = {}
        for k in sorted_ks:
            selected: list[str] = []
            for lbl in labels:
                selected.extend(shuffled_by_label[lbl][: min(k, len(shuffled_by_label[lbl]))])
            seed_map[str(k)] = selected
        manifests[str(seed)] = seed_map
    return manifests


def save_processed_dataset(
    out_dir: Path,
    dataset_name: str,
    splits: dict[str, list[StanceRecord]],
    manifests: dict[str, dict[str, list[str]]],
    cv_folds: list[dict[str, list[str]]] | None = None,
) -> None:
    """Persist processed JSONL splits, few-shot manifests, and optional CV folds."""
    ds_dir = out_dir / dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    for split, recs in splits.items():
        path = ds_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    (ds_dir / "few_shot_manifests.json").write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if cv_folds is not None:
        (ds_dir / "cv_folds.json").write_text(
            json.dumps(cv_folds, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def load_processed_split(processed_dir: Path, dataset_name: str, split: str) -> list[StanceRecord]:
    """Load a processed JSONL split back into StanceRecord objects."""
    path = processed_dir / dataset_name / f"{split}.jsonl"
    records: list[StanceRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(StanceRecord(**json.loads(line)))
    return records


def load_few_shot_manifests(processed_dir: Path, dataset_name: str) -> dict[str, dict[str, list[str]]]:
    """Load nested few-shot manifests for a prepared dataset."""
    path = processed_dir / dataset_name / "few_shot_manifests.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_cv_folds(processed_dir: Path, dataset_name: str) -> list[dict[str, list[str]]]:
    """Load precomputed StratifiedGroupKFold splits if present."""
    path = processed_dir / dataset_name / "cv_folds.json"
    return json.loads(path.read_text(encoding="utf-8"))


def select_few_shot_records(
    train_records: list[StanceRecord],
    manifests: dict[str, dict[str, list[str]]],
    k: int | str,
    seed: int,
) -> list[StanceRecord]:
    """Return full train_records when k == 'full', otherwise exact manifest subset."""
    if str(k) == "full":
        return list(train_records)
    target_ids = set(manifests[str(seed)][str(k)])
    return [r for r in train_records if r.id in target_ids]
