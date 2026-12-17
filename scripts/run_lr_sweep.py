"""Faz 1C: Fair validation/CV-only Learning Rate sweep for CLS and ATP."""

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

from src.data import (  # noqa: E402
    load_cv_folds,
    load_few_shot_manifests,
    load_processed_split,
    select_few_shot_records,
)
from src.train_eval import run_single_experiment  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fair val/CV-only LR sweep for CLS vs ATP.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--dataset", choices=["polistance_tr", "wiki_stance_tr", "all"], default="all")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    results_dir = ROOT / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "best_lrs.json"

    best_lrs: dict = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t_cfg = cfg["training"]
    targets = list(cfg["datasets"].keys()) if args.dataset == "all" else [args.dataset]
    model_keys = ["modernbert_tr", "tabibert", "berturk"]

    for ds_name in targets:
        ds_cfg = cfg["datasets"][ds_name]
        best_lrs.setdefault(ds_name, {})
        train_all = load_processed_split(processed_dir, ds_name, "train")
        val_recs = load_processed_split(processed_dir, ds_name, "val")
        manifests = load_few_shot_manifests(processed_dir, ds_name)
        pool_map = {r.id: r for r in train_all + val_recs}
        cv_folds = load_cv_folds(processed_dir, ds_name) if ds_name == "wiki_stance_tr" else None

        for mkey in model_keys:
            if ds_name == "polistance_tr" and mkey == "tabibert":
                # Suite B evaluates ModernBERT-TR and BERTurk on polistance_tr
                continue
            best_lrs[ds_name].setdefault(mkey, {})
            model_id = cfg["models"][mkey]

            for method in ("cls", "atp"):
                if method in best_lrs[ds_name][mkey] and not args.overwrite:
                    print(f"[SKIP] LR already selected for {ds_name}/{mkey}/{method}")
                    continue

                lr_grid = t_cfg["lr_grid_cls"] if method == "cls" else t_cfg["lr_grid_atp"]
                verb_mode = "word_tr" if method == "atp" else None
                verb_map = ds_cfg["verbalizers"]["word_tr"] if method == "atp" else None

                scores_by_lr: dict[str, float] = {}
                for lr in lr_grid:
                    if cv_folds is not None:
                        active_folds = cv_folds if mkey == "modernbert_tr" else cv_folds[:3]
                        fold_f1s = []
                        for fold in active_folds:
                            f_tr = [pool_map[rid] for rid in fold["train_ids"] if rid in pool_map]
                            f_va = [pool_map[rid] for rid in fold["val_ids"] if rid in pool_map]
                            res = run_single_experiment(
                                dataset_name=ds_name,
                                model_id=model_id,
                                method=method,
                                verbalizer_mode=verb_mode,
                                verbalizer_map=verb_map,
                                train_records=f_tr,
                                val_records=f_va,
                                test_records=[],
                                labels=ds_cfg["labels"],
                                k_label="full",
                                seed=42,
                                max_length=ds_cfg["max_length"],
                                batch_size=ds_cfg["batch_size"],
                                grad_accum_steps=ds_cfg["grad_accum_steps"],
                                lr=float(lr),
                                weight_decay=t_cfg["weight_decay"],
                                warmup_ratio=t_cfg["warmup_ratio"],
                                max_grad_norm=t_cfg["max_grad_norm"],
                                epochs=t_cfg["epochs_full"],
                                patience=t_cfg["patience"],
                                gradient_checkpointing=t_cfg["gradient_checkpointing"],
                                evaluate_test=False,
                            )
                            fold_f1s.append(res["val"]["macro_f1"])
                        scores_by_lr[str(lr)] = round(statistics.mean(fold_f1s), 4)
                    else:
                        sub_tr = select_few_shot_records(train_all, manifests, 32, 42)
                        res = run_single_experiment(
                            dataset_name=ds_name,
                            model_id=model_id,
                            method=method,
                            verbalizer_mode=verb_mode,
                            verbalizer_map=verb_map,
                            train_records=sub_tr,
                            val_records=val_recs,
                            test_records=[],
                            labels=ds_cfg["labels"],
                            k_label="32",
                            seed=42,
                            max_length=ds_cfg["max_length"],
                            batch_size=ds_cfg["batch_size"],
                            grad_accum_steps=ds_cfg["grad_accum_steps"],
                            lr=float(lr),
                            weight_decay=t_cfg["weight_decay"],
                            warmup_ratio=t_cfg["warmup_ratio"],
                            max_grad_norm=t_cfg["max_grad_norm"],
                            epochs=t_cfg["epochs_few_shot"],
                            patience=t_cfg["patience"],
                            min_few_shot_steps=t_cfg["min_few_shot_steps"],
                            max_few_shot_epochs=t_cfg["max_few_shot_epochs"],
                            few_shot_batch_size=t_cfg["few_shot_batch_size"],
                            gradient_checkpointing=t_cfg["gradient_checkpointing"],
                            evaluate_test=False,
                        )
                        scores_by_lr[str(lr)] = round(res["val"]["macro_f1"], 4)

                best_lr_str = max(scores_by_lr, key=lambda k: scores_by_lr[k])
                best_lrs[ds_name][mkey][method] = {
                    "best_lr": float(best_lr_str),
                    "val_scores": scores_by_lr,
                }
                out_path.write_text(json.dumps(best_lrs, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[LR] {ds_name}/{mkey}/{method} -> best={best_lr_str} ({scores_by_lr})")


if __name__ == "__main__":
    main()
