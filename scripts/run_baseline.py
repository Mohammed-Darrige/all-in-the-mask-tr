"""Faz 1: Run tuned Word+Char TF-IDF (LogReg & LinearSVC) Kill-Gate baseline."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline_tfidf import run_tfidf_eval  # noqa: E402
from src.data import (  # noqa: E402
    load_cv_folds,
    load_few_shot_manifests,
    load_processed_split,
    select_few_shot_records,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tuned TF-IDF + LogReg/LinearSVC baseline.")
    parser.add_argument("--dataset", choices=["polistance_tr", "wiki_stance_tr", "all"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    out_dir = args.output_dir or (ROOT / cfg["paths"]["results_dir"] / "baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    b_cfg = cfg["baseline"]
    c_grid = b_cfg["c_grid"]
    seeds_fs = cfg["training"]["seeds_few_shot"]
    seeds_lg = cfg["training"]["seeds_large"]
    targets = list(cfg["datasets"].keys()) if args.dataset == "all" else [args.dataset]

    for ds_name in targets:
        ds_cfg = cfg["datasets"][ds_name]
        train_recs = load_processed_split(processed_dir, ds_name, "train")
        val_recs = load_processed_split(processed_dir, ds_name, "val")
        test_recs = load_processed_split(processed_dir, ds_name, "test")
        manifests = load_few_shot_manifests(processed_dir, ds_name)
        cv_folds = load_cv_folds(processed_dir, ds_name) if ds_name == "wiki_stance_tr" else None

        full_res = {}
        for clf_type in ("logreg", "linearsvc"):
            full_res[clf_type] = run_tfidf_eval(
                train_recs,
                val_recs,
                test_recs,
                labels=ds_cfg["labels"],
                classifier_type=clf_type,
                c_grid=c_grid,
                use_target=True,
                kill_gate_macro_f1=b_cfg["kill_gate_macro_f1"],
                word_ngram_range=tuple(b_cfg["word_ngram_range"]),
                char_ngram_range=tuple(b_cfg["char_ngram_range"]),
                max_features_word=b_cfg["max_features_word"],
                max_features_char=b_cfg["max_features_char"],
                cv_folds=cv_folds,
            )

        few_shot_res: dict = {}
        for k in ds_cfg["few_shot_k"]:
            seeds = seeds_fs if int(k) <= 32 else seeds_lg
            seed_f1s = []
            for seed in seeds:
                sub_train = select_few_shot_records(train_recs, manifests, k, seed)
                res = run_tfidf_eval(
                    sub_train,
                    val_recs,
                    test_recs,
                    labels=ds_cfg["labels"],
                    classifier_type="logreg",
                    c_grid=c_grid,
                    use_target=True,
                    kill_gate_macro_f1=b_cfg["kill_gate_macro_f1"],
                )
                seed_f1s.append(res["test"]["macro_f1"])
            few_shot_res[str(k)] = {
                "test_macro_f1_mean": round(statistics.mean(seed_f1s), 4),
                "test_macro_f1_std": round(statistics.stdev(seed_f1s), 4) if len(seed_f1s) > 1 else 0.0,
                "per_seed": seed_f1s,
            }

        payload = {"dataset": ds_name, "full": full_res, "few_shot": few_shot_res}
        out_path = out_dir / f"tfidf_{ds_name}.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{ds_name}] TF-IDF LogReg Full={full_res['logreg']['test']['macro_f1']:.4f} (C={full_res['logreg']['best_c']}) | "
            f"LinearSVC Full={full_res['linearsvc']['test']['macro_f1']:.4f} (C={full_res['linearsvc']['best_c']}) | "
            f"Kill-Gate={full_res['logreg']['kill_gate_passed']}"
        )


if __name__ == "__main__":
    main()
