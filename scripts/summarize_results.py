"""Faz 5: Aggregate results, run paired bootstrap tests, extract errors, and plot curves."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_processed_split  # noqa: E402
from src.reporting import (  # noqa: E402
    aggregate_runs,
    extract_error_examples,
    load_baseline_results,
    load_experiment_results,
    paired_bootstrap_test,
    plot_learning_curves,
    write_summary_markdown,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize experiment results, stats, and plots.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--results-dir", type=Path, default=None)
    return parser.parse_args(argv)


def _find_run(runs, dataset, model_key_substr, method, verb, mlm_w, k, seed=42):
    for r in runs:
        if (
            r["dataset"] == dataset
            and model_key_substr in r["model_id"].lower()
            and r["method"] == method
            and r["verbalizer_mode"] == verb
            and math.isclose(float(r.get("mlm_aux_weight", 0.0)), float(mlm_w), abs_tol=1e-9)
            and str(r["k"]) == str(k)
            and r["seed"] == seed
            and r.get("test_preds") is not None
        ):
            return r
    return None


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root_resolved = ROOT.resolve()
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    results_dir = (args.results_dir or (ROOT / cfg["paths"]["results_dir"])).resolve()
    if not results_dir.is_relative_to(root_resolved):
        raise ValueError("results_dir must reside within the repository root")

    runs = load_experiment_results(results_dir)
    baselines = load_baseline_results(results_dir)
    summary = aggregate_runs(runs)

    stat_tests = []
    error_samples = {}

    for ds_name, ds_cfg in cfg["datasets"].items():
        labels = ds_cfg["labels"]
        label_to_id = {lbl: i for i, lbl in enumerate(labels)}
        test_recs = load_processed_split(processed_dir, ds_name, "test")
        y_true = [label_to_id[r.label] for r in test_recs]

        for k_val in ["32", "full"]:
            r_cls = _find_run(runs, ds_name, "modernbert", "cls", "cls", 0.0, k_val, seed=42)
            r_atp_w = _find_run(runs, ds_name, "modernbert", "atp", "word_tr", 0.0, k_val, seed=42)
            r_atp_l = _find_run(runs, ds_name, "modernbert", "atp", "letter", 0.0, k_val, seed=42)
            r_pcls = _find_run(runs, ds_name, "modernbert", "prompted_cls", "prompted_cls", 0.0, k_val, seed=42)
            r_mlm = _find_run(runs, ds_name, "modernbert", "atp", "word_tr", 0.2, k_val, seed=42)

            if r_atp_w and r_cls:
                st = paired_bootstrap_test(y_true, r_atp_w["test_preds"], r_cls["test_preds"], labels)
                stat_tests.append({"dataset": ds_name, "k": k_val, "label": "ATP(word_tr) vs CLS", **st})
                if k_val == "full":
                    error_samples[ds_name] = extract_error_examples(
                        test_recs, r_cls["test_preds"], r_atp_w["test_preds"], labels, max_examples=12
                    )
            if r_atp_w and r_atp_l:
                st = paired_bootstrap_test(y_true, r_atp_w["test_preds"], r_atp_l["test_preds"], labels)
                stat_tests.append({"dataset": ds_name, "k": k_val, "label": "ATP(word_tr) vs ATP(letter)", **st})
            if r_pcls and r_cls:
                st = paired_bootstrap_test(y_true, r_pcls["test_preds"], r_cls["test_preds"], labels)
                stat_tests.append({"dataset": ds_name, "k": k_val, "label": "Prompted-CLS vs CLS", **st})
            if r_mlm and r_atp_w:
                st = paired_bootstrap_test(y_true, r_mlm["test_preds"], r_atp_w["test_preds"], labels)
                stat_tests.append({"dataset": ds_name, "k": k_val, "label": "ATP+MLM20 vs ATP(word_tr)", **st})

    (results_dir / "statistical_tests.json").write_text(
        json.dumps(stat_tests, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "error_analysis_samples.json").write_text(
        json.dumps(error_samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path = write_summary_markdown(summary, baselines, stat_tests, results_dir / "summary_table.md")
    plots = plot_learning_curves(summary, baselines, results_dir)
    print(f"Summary: {md_path} | Stat tests: {len(stat_tests)} | Plots: {[p.name for p in plots]}")


if __name__ == "__main__":
    main()
