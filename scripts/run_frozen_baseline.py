"""Faz 1B: Frozen Encoder Mean-Pool Embeddings + Tuned L2 LogisticRegression Probe."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline_frozen import evaluate_frozen_probe, extract_mean_pool_embeddings  # noqa: E402
from src.data import (  # noqa: E402
    load_cv_folds,
    load_few_shot_manifests,
    load_processed_split,
    select_few_shot_records,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen encoder embedding linear probe.")
    parser.add_argument("--dataset", choices=["polistance_tr", "wiki_stance_tr", "all"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    out_dir = ROOT / cfg["paths"]["results_dir"] / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    c_grid = cfg["baseline"]["frozen_c_grid"]
    seeds_fs = cfg["training"]["seeds_few_shot"]
    seeds_lg = cfg["training"]["seeds_large"]
    targets = list(cfg["datasets"].keys()) if args.dataset == "all" else [args.dataset]
    model_keys = ["modernbert_tr", "berturk"]

    for ds_name in targets:
        ds_cfg = cfg["datasets"][ds_name]
        labels = ds_cfg["labels"]
        label_to_id = {lbl: i for i, lbl in enumerate(labels)}

        train_recs = load_processed_split(processed_dir, ds_name, "train")
        val_recs = load_processed_split(processed_dir, ds_name, "val")
        test_recs = load_processed_split(processed_dir, ds_name, "test")
        manifests = load_few_shot_manifests(processed_dir, ds_name)

        y_train = [label_to_id[r.label] for r in train_recs]
        y_val = [label_to_id[r.label] for r in val_recs]
        y_test = [label_to_id[r.label] for r in test_recs]
        id_to_train_idx = {r.id: i for i, r in enumerate(train_recs)}

        train_topics = {r.target for r in train_recs if r.target}
        test_topics = [r.target for r in test_recs] if any(r.target for r in test_recs) else None

        cv_folds_raw = load_cv_folds(processed_dir, ds_name) if ds_name == "wiki_stance_tr" else None

        for mkey in model_keys:
            model_id = cfg["models"][mkey]
            out_path = out_dir / f"frozen_{mkey}_{ds_name}.json"
            if out_path.exists():
                print(f"[SKIP] Exists: {out_path.name}")
                continue

            x_tr = extract_mean_pool_embeddings(model_id, train_recs, max_length=ds_cfg["max_length"])
            x_va = extract_mean_pool_embeddings(model_id, val_recs, max_length=ds_cfg["max_length"])
            x_te = extract_mean_pool_embeddings(model_id, test_recs, max_length=ds_cfg["max_length"])

            cv_splits = None
            x_pool = None
            y_pool = None
            if cv_folds_raw is not None:
                pool_recs = train_recs + val_recs
                pool_id_to_idx = {r.id: i for i, r in enumerate(pool_recs)}
                x_pool = np.vstack([x_tr, x_va])
                y_pool = y_train + y_val
                cv_splits = [
                    (
                        [pool_id_to_idx[rid] for rid in f["train_ids"] if rid in pool_id_to_idx],
                        [pool_id_to_idx[rid] for rid in f["val_ids"] if rid in pool_id_to_idx],
                    )
                    for f in cv_folds_raw
                ]

            full_res = evaluate_frozen_probe(
                x_tr, y_train, x_va, y_val, x_te, y_test, labels,
                c_grid=c_grid, train_topics=train_topics, test_topics=test_topics,
                cv_splits=cv_splits, x_pool=x_pool, y_pool=y_pool,
            )

            few_shot_res: dict = {}
            for k in ds_cfg["few_shot_k"]:
                seeds = seeds_fs if int(k) <= 32 else seeds_lg
                seed_f1s = []
                per_seed_preds = {}
                for seed in seeds:
                    sub_recs = select_few_shot_records(train_recs, manifests, k, seed)
                    sub_idx = [id_to_train_idx[r.id] for r in sub_recs]
                    res = evaluate_frozen_probe(
                        x_tr[sub_idx], [y_train[i] for i in sub_idx],
                        x_va, y_val, x_te, y_test, labels,
                        c_grid=c_grid, train_topics=train_topics, test_topics=test_topics,
                    )
                    seed_f1s.append(res["test"]["macro_f1"])
                    per_seed_preds[str(seed)] = res["test_preds"]
                few_shot_res[str(k)] = {
                    "test_macro_f1_mean": round(statistics.mean(seed_f1s), 4),
                    "test_macro_f1_std": round(statistics.stdev(seed_f1s), 4) if len(seed_f1s) > 1 else 0.0,
                    "per_seed": seed_f1s,
                    "per_seed_preds": per_seed_preds,
                }

            payload = {
                "dataset": ds_name,
                "model_key": mkey,
                "model_id": model_id,
                "full": full_res,
                "few_shot": few_shot_res,
            }
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"[{ds_name}] Frozen {mkey} Full Test Macro-F1={full_res['test']['macro_f1']:.4f} "
                f"(C={full_res['best_c']})"
            )


if __name__ == "__main__":
    main()
