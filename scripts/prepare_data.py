"""Faz 0: Download, clean, audit, and persist Turkish stance datasets with 5-fold topic CV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    audit_splits,
    build_few_shot_manifests,
    build_topic_group_folds,
    deduplicate_against_eval,
    download_polistance_tr,
    download_wiki_stance_tr,
    load_polistance_tr,
    load_wiki_stance_tr,
    save_processed_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare Turkish stance datasets.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    seeds = cfg["training"]["seeds_few_shot"]

    report: dict = {}

    # 1. PoliStance-TR
    ps_cfg = cfg["datasets"]["polistance_tr"]
    ps_paths = download_polistance_tr(raw_dir, ps_cfg["source_urls"], force=args.force_download)
    ps_splits, ps_dropped = load_polistance_tr(ps_paths, ps_cfg["label_map"])
    ps_splits, ps_dedup = deduplicate_against_eval(ps_splits)
    ps_audit = audit_splits(ps_splits)
    ps_manifests = build_few_shot_manifests(
        ps_splits["train"], ps_cfg["labels"], ps_cfg["few_shot_k"], seeds
    )
    save_processed_dataset(processed_dir, "polistance_tr", ps_splits, ps_manifests)
    report["polistance_tr"] = {"dropped": ps_dropped, "dedup": ps_dedup, **ps_audit}

    # 2. Wiki-Stance-TR (cleaned + 5-fold topic-grouped CV on train+val)
    ws_cfg = cfg["datasets"]["wiki_stance_tr"]
    ws_paths = download_wiki_stance_tr(raw_dir, ws_cfg["source_urls"], force=args.force_download)
    ws_splits, ws_dropped = load_wiki_stance_tr(
        ws_paths,
        keep_labels=ws_cfg["labels"],
        drop_labels=ws_cfg.get("drop_labels", ["merge"]),
        min_words=ws_cfg.get("min_words", 4),
    )
    ws_splits, ws_dedup = deduplicate_against_eval(ws_splits)
    ws_audit = audit_splits(ws_splits)
    ws_manifests = build_few_shot_manifests(
        ws_splits["train"], ws_cfg["labels"], ws_cfg["few_shot_k"], seeds
    )
    ws_cv_folds = build_topic_group_folds(
        ws_splits["train"],
        ws_splits["val"],
        n_splits=ws_cfg.get("cv_folds", 5),
        seed=42,
    )
    save_processed_dataset(
        processed_dir, "wiki_stance_tr", ws_splits, ws_manifests, cv_folds=ws_cv_folds
    )
    report["wiki_stance_tr"] = {
        "dropped": ws_dropped,
        "dedup": ws_dedup,
        "cv_folds": len(ws_cv_folds),
        **ws_audit,
    }

    report_path = processed_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
