"""Faz 2-4: Run CLS, Prompted-CLS, and ATP ([MASK] + optional 20% MLM aux) experiments."""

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
    load_few_shot_manifests,
    load_processed_split,
    select_few_shot_records,
)
from src.train_eval import run_single_experiment  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Turkish Stance ATP vs. Fair Baselines.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--dataset", choices=["polistance_tr", "wiki_stance_tr"], default="wiki_stance_tr")
    parser.add_argument("--model", choices=["modernbert_tr", "tabibert", "berturk"], default="modernbert_tr")
    parser.add_argument("--method", choices=["cls", "prompted_cls", "atp"], default="atp")
    parser.add_argument("--verbalizer", default="letter")
    parser.add_argument("--mlm-aux-weight", type=float, default=0.0)
    parser.add_argument("--k", default="32", help="Few-shot k per class (e.g. 16, 32, 64) or 'full'.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--suite", choices=["wiki_all", "polistance_all"], default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve_lr(cfg: dict, best_lrs: dict, dataset: str, model_key: str, method: str) -> float:
    lookup_method = "cls" if method == "prompted_cls" else method
    if dataset in best_lrs and model_key in best_lrs[dataset] and lookup_method in best_lrs[dataset][model_key]:
        return float(best_lrs[dataset][model_key][lookup_method]["best_lr"])
    return float(cfg["training"]["lr_atp"] if method == "atp" else cfg["training"]["lr_cls"])


def _run_and_save(
    cfg: dict,
    best_lrs: dict,
    dataset_name: str,
    model_key: str,
    method: str,
    verbalizer_mode: str,
    k_val: str,
    seed: int,
    mlm_aux_weight: float = 0.0,
    overwrite: bool = False,
) -> Path:
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    runs_dir = ROOT / cfg["paths"]["results_dir"] / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    verb_tag = verbalizer_mode if method == "atp" else method
    aux_tag = f"__mlm{int(round(mlm_aux_weight * 100))}" if (method == "atp" and mlm_aux_weight > 0) else ""
    out_file = runs_dir / f"{dataset_name}__{model_key}__{method}__{verb_tag}{aux_tag}__k{k_val}__s{seed}.json"
    if out_file.exists() and not overwrite:
        print(f"[SKIP] Exists: {out_file.name}")
        return out_file

    ds_cfg = cfg["datasets"][dataset_name]
    t_cfg = cfg["training"]
    model_id = cfg["models"][model_key]
    lr = _resolve_lr(cfg, best_lrs, dataset_name, model_key, method)

    train_all = load_processed_split(processed_dir, dataset_name, "train")
    val_recs = load_processed_split(processed_dir, dataset_name, "val")
    test_recs = load_processed_split(processed_dir, dataset_name, "test")
    manifests = load_few_shot_manifests(processed_dir, dataset_name)
    train_sub = select_few_shot_records(train_all, manifests, k_val, seed)

    is_full = str(k_val) == "full"
    epochs = t_cfg["epochs_full"] if is_full else t_cfg["epochs_few_shot"]
    verb_map = ds_cfg["verbalizers"][verbalizer_mode] if method == "atp" else None

    result = run_single_experiment(
        dataset_name=dataset_name,
        model_id=model_id,
        method=method,
        verbalizer_mode=verbalizer_mode if method == "atp" else None,
        verbalizer_map=verb_map,
        train_records=train_sub,
        val_records=val_recs,
        test_records=test_recs,
        labels=ds_cfg["labels"],
        k_label=str(k_val),
        seed=seed,
        max_length=ds_cfg["max_length"],
        batch_size=ds_cfg["batch_size"],
        grad_accum_steps=ds_cfg["grad_accum_steps"],
        lr=lr,
        weight_decay=t_cfg["weight_decay"],
        warmup_ratio=t_cfg["warmup_ratio"],
        max_grad_norm=t_cfg["max_grad_norm"],
        epochs=epochs,
        patience=t_cfg["patience"],
        min_few_shot_steps=t_cfg["min_few_shot_steps"],
        max_few_shot_epochs=t_cfg["max_few_shot_epochs"],
        few_shot_batch_size=t_cfg["few_shot_batch_size"],
        mlm_aux_weight=mlm_aux_weight,
        mlm_mask_prob=t_cfg["mlm_mask_prob"],
        gradient_checkpointing=t_cfg["gradient_checkpointing"],
        num_workers=t_cfg["num_workers"],
    )
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[DONE] {out_file.name} | lr={lr} | steps={result['total_optimizer_steps']} | "
        f"Test Macro-F1={result['test']['macro_f1']:.4f} | VRAM={result['peak_vram_mb']} MB | {result['elapsed_sec']}s"
    )
    return out_file


def _run_wiki_suite(cfg: dict, best_lrs: dict, overwrite: bool) -> None:
    t_cfg = cfg["training"]
    seeds_fs = t_cfg["seeds_few_shot"]
    seeds_lg = t_cfg["seeds_large"]

    # 1. ModernBERT-TR full learning curve + ablations
    for k_val in ["16", "32", "64", "128", "full"]:
        seeds = seeds_fs if k_val in ("16", "32") else seeds_lg
        for s in seeds:
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "modernbert_tr", "cls", "cls", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "modernbert_tr", "atp", "letter", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "modernbert_tr", "atp", "word_tr", k_val, s, 0.0, overwrite)

    for k_val in ["32", "full"]:
        for s in seeds_lg:
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "modernbert_tr", "prompted_cls", "prompted_cls", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "modernbert_tr", "atp", "word_tr", k_val, s, t_cfg["mlm_aux_weight"], overwrite)

    # 2. TabiBERT (Byte-level BPE comparison)
    for k_val in ["32", "128", "full"]:
        for s in seeds_lg:
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "tabibert", "cls", "cls", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "tabibert", "atp", "letter", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "tabibert", "atp", "word_tr", k_val, s, 0.0, overwrite)

    # 3. BERTurk baseline
    for k_val in ["32", "full"]:
        for s in seeds_lg:
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "berturk", "cls", "cls", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "berturk", "atp", "letter", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "wiki_stance_tr", "berturk", "atp", "word_tr", k_val, s, 0.0, overwrite)


def _run_polistance_suite(cfg: dict, best_lrs: dict, overwrite: bool) -> None:
    t_cfg = cfg["training"]
    seeds_fs = t_cfg["seeds_few_shot"]
    seeds_lg = t_cfg["seeds_large"]

    # 1. ModernBERT-TR full learning curve + ablations
    for k_val in ["16", "32", "64", "128", "256", "full"]:
        seeds = seeds_fs if k_val in ("16", "32") else seeds_lg
        for s in seeds:
            _run_and_save(cfg, best_lrs, "polistance_tr", "modernbert_tr", "cls", "cls", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "polistance_tr", "modernbert_tr", "atp", "letter", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "polistance_tr", "modernbert_tr", "atp", "word_tr", k_val, s, 0.0, overwrite)

    for k_val in ["32", "full"]:
        for s in seeds_lg:
            _run_and_save(cfg, best_lrs, "polistance_tr", "modernbert_tr", "prompted_cls", "prompted_cls", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "polistance_tr", "modernbert_tr", "atp", "word_tr", k_val, s, t_cfg["mlm_aux_weight"], overwrite)

    # 2. BERTurk baseline
    for k_val in ["32", "full"]:
        for s in seeds_lg:
            _run_and_save(cfg, best_lrs, "polistance_tr", "berturk", "cls", "cls", k_val, s, 0.0, overwrite)
            _run_and_save(cfg, best_lrs, "polistance_tr", "berturk", "atp", "word_tr", k_val, s, 0.0, overwrite)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    best_lr_path = ROOT / cfg["paths"]["results_dir"] / "best_lrs.json"
    best_lrs = json.loads(best_lr_path.read_text(encoding="utf-8")) if best_lr_path.exists() else {}

    if args.suite == "wiki_all":
        _run_wiki_suite(cfg, best_lrs, args.overwrite)
        return
    if args.suite == "polistance_all":
        _run_polistance_suite(cfg, best_lrs, args.overwrite)
        return
    if args.pilot:
        for method in ("cls", "atp"):
            _run_and_save(cfg, best_lrs, args.dataset, args.model, method, "letter", "32", 42, 0.0, args.overwrite)
        return

    _run_and_save(
        cfg, best_lrs, args.dataset, args.model, args.method, args.verbalizer,
        args.k, args.seed, args.mlm_aux_weight, args.overwrite,
    )


if __name__ == "__main__":
    main()
