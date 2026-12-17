"""Result aggregation, paired bootstrap significance tests, error analysis, and plots."""

from __future__ import annotations

import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

from src.data import StanceRecord


def load_experiment_results(results_dir: Path) -> list[dict[str, Any]]:
    """Load all individual run JSON files from results/runs/."""
    runs_dir = results_dir / "runs"
    if not runs_dir.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(runs_dir.glob("*.json"))]


def load_baseline_results(results_dir: Path) -> dict[str, Any]:
    """Load TF-IDF and Frozen-Embedding baseline JSON files from results/baselines/."""
    base_dir = results_dir / "baselines"
    out: dict[str, Any] = {"tfidf": {}, "frozen": {}}
    if not base_dir.exists():
        return out
    for p in sorted(base_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if p.name.startswith("tfidf_"):
            out["tfidf"][data["dataset"]] = data
        elif p.name.startswith("frozen_"):
            out["frozen"][(data["dataset"], data["model_key"])] = data
    return out


def paired_bootstrap_test(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    labels: list[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-sided paired bootstrap test comparing Macro-F1(pred_a) - Macro-F1(pred_b)."""
    n = len(y_true)
    if n == 0 or len(pred_a) != n or len(pred_b) != n:
        raise ValueError("y_true, pred_a, pred_b must have equal non-zero length.")

    label_idx = list(range(len(labels)))
    obs_a = float(f1_score(y_true, pred_a, labels=label_idx, average="macro", zero_division=0))
    obs_b = float(f1_score(y_true, pred_b, labels=label_idx, average="macro", zero_division=0))
    obs_diff = obs_a - obs_b

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idx]
        pa = [pred_a[i] for i in idx]
        pb = [pred_b[i] for i in idx]
        fa = float(f1_score(yt, pa, labels=label_idx, average="macro", zero_division=0))
        fb = float(f1_score(yt, pb, labels=label_idx, average="macro", zero_division=0))
        diffs.append(fa - fb)

    diffs_sorted = sorted(diffs)
    ci_lo = diffs_sorted[int(0.025 * n_boot)]
    ci_hi = diffs_sorted[int(0.975 * n_boot)]
    # Two-sided p-value under centered null
    p_le = sum(1 for d in diffs if d <= 0.0) / n_boot
    p_ge = sum(1 for d in diffs if d >= 0.0) / n_boot
    p_val = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "macro_f1_a": round(obs_a, 4),
        "macro_f1_b": round(obs_b, 4),
        "delta_macro_f1": round(obs_diff, 4),
        "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "p_value": round(p_val, 4),
        "significant_005": bool(p_val < 0.05),
    }


def extract_error_examples(
    test_records: Sequence[StanceRecord],
    pred_cls: Sequence[int],
    pred_atp: Sequence[int],
    labels: list[str],
    max_examples: int = 12,
) -> list[dict[str, Any]]:
    """Extract real Turkish test examples where ATP and CLS disagree or both fail."""
    examples: list[dict[str, Any]] = []
    buckets = {"atp_wins": [], "cls_wins": [], "both_wrong": []}
    for rec, pc, pa in zip(test_records, pred_cls, pred_atp):
        c_lbl, a_lbl = labels[pc], labels[pa]
        entry = {
            "id": rec.id,
            "target": rec.target,
            "text": rec.text[:300],
            "true_label": rec.label,
            "cls_pred": c_lbl,
            "atp_pred": a_lbl,
        }
        if a_lbl == rec.label and c_lbl != rec.label:
            buckets["atp_wins"].append({"category": "atp_wins", **entry})
        elif c_lbl == rec.label and a_lbl != rec.label:
            buckets["cls_wins"].append({"category": "cls_wins", **entry})
        elif c_lbl != rec.label and a_lbl != rec.label:
            buckets["both_wrong"].append({"category": "both_wrong", **entry})

    per_bucket = max(1, max_examples // 3)
    for b in ("atp_wins", "cls_wins", "both_wrong"):
        examples.extend(buckets[b][:per_bucket])
    return examples[:max_examples]


def aggregate_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group runs by (dataset, model_id, method, verbalizer_mode, mlm_aux_weight, k)."""
    groups: dict[tuple[str, str, str, str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        if r.get("test") is None:
            continue
        key = (
            r["dataset"],
            r["model_id"],
            r["method"],
            r["verbalizer_mode"],
            float(r.get("mlm_aux_weight", 0.0)),
            str(r["k"]),
        )
        groups[key].append(r)

    summary = []
    for (dataset, model_id, method, verb, aux_w, k), items in sorted(groups.items()):
        f1s = [x["test"]["macro_f1"] for x in items]
        accs = [x["test"]["accuracy"] for x in items]
        vrams = [x.get("peak_vram_mb", 0.0) for x in items]
        row: dict[str, Any] = {
            "dataset": dataset,
            "model_id": model_id,
            "method": method,
            "verbalizer_mode": verb,
            "mlm_aux_weight": aux_w,
            "k": k,
            "n_seeds": len(items),
            "test_macro_f1_mean": round(statistics.mean(f1s), 4),
            "test_macro_f1_std": round(statistics.stdev(f1s), 4) if len(f1s) > 1 else 0.0,
            "test_acc_mean": round(statistics.mean(accs), 4),
            "peak_vram_mb_max": round(max(vrams), 1),
        }
        if method == "atp" and items[0]["test"].get("unconstrained_exact_match_acc") is not None:
            em = [x["test"]["unconstrained_exact_match_acc"] for x in items]
            iv = [x["test"]["in_verbalizer_rate"] for x in items]
            row["unconstrained_em_mean"] = round(statistics.mean(em), 4)
            row["in_verbalizer_rate_mean"] = round(statistics.mean(iv), 4)
        if items[0]["test"].get("unseen_topic_macro_f1") is not None:
            utf1 = [x["test"]["unseen_topic_macro_f1"] for x in items]
            row["unseen_topic_f1_mean"] = round(statistics.mean(utf1), 4)
        summary.append(row)
    return summary


def write_summary_markdown(
    summary_rows: list[dict[str, Any]],
    baselines: dict[str, Any],
    stat_tests: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Render aggregated results, baselines, and bootstrap tests to Markdown."""
    lines = ["# Deney Sonuç Özeti (Sertleştirilmiş Protokol: ATP vs. Adil Rakipler)\n"]

    tfidf_map = baselines.get("tfidf", {})
    if tfidf_map:
        lines.append("## 1. TF-IDF Kill-Gate Taban Sonuçları\n")
        lines.append("| Veri Seti | Sınıflandırıcı | En İyi C | Tam Veri Macro-F1 | Doğruluk | Kill-Gate (<=0.85) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
        for ds, b in sorted(tfidf_map.items()):
            for clf_name in ("logreg", "linearsvc"):
                if clf_name in b.get("full", {}):
                    res = b["full"][clf_name]
                    status = "GEÇTİ" if res["kill_gate_passed"] else "BAŞARISIZ"
                    lines.append(
                        f"| `{ds}` | `{clf_name}` | {res['best_c']} | "
                        f"{res['test']['macro_f1']:.4f} | {res['test']['accuracy']:.4f} | {status} |"
                    )
        lines.append("")

    frozen_map = baselines.get("frozen", {})
    if frozen_map:
        lines.append("## 2. Donmuş Encoder Embedding + Ayarlı L2 LogReg (Linear Probe)\n")
        lines.append("| Veri Seti | Omurga | k | Test Macro-F1 (Ort ± Std) |")
        lines.append("| :--- | :--- | :---: | :---: |")
        for (ds, mkey), data in sorted(frozen_map.items()):
            for k_val, item in data.get("few_shot", {}).items():
                lines.append(
                    f"| `{ds}` | `{mkey}` | `{k_val}` | "
                    f"{item['test_macro_f1_mean']:.4f} ± {item['test_macro_f1_std']:.4f} |"
                )
            full_item = data.get("full")
            if full_item:
                lines.append(
                    f"| `{ds}` | `{mkey}` | `full` | {full_item['test']['macro_f1']:.4f} |"
                )
        lines.append("")

    if summary_rows:
        lines.append("## 3. İnce Ayarlı Model Karşılaştırma Tablosu\n")
        lines.append(
            "| Veri Seti | Omurga | Yöntem | Verbalizer | MLM Aux | k | Seed | Test Macro-F1 | Test Acc | Unseen-Topic F1 | Max VRAM (MB) |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in summary_rows:
            short_m = r["model_id"].split("/")[-1]
            f1_str = f"{r['test_macro_f1_mean']:.4f} ± {r['test_macro_f1_std']:.4f}"
            ut_str = f"{r['unseen_topic_f1_mean']:.4f}" if "unseen_topic_f1_mean" in r else "—"
            lines.append(
                f"| `{r['dataset']}` | `{short_m}` | `{r['method']}` | `{r['verbalizer_mode']}` | "
                f"{r['mlm_aux_weight']:.1f} | `{r['k']}` | {r['n_seeds']} | {f1_str} | "
                f"{r['test_acc_mean']:.4f} | {ut_str} | {r['peak_vram_mb_max']} |"
            )
        lines.append("")

    if stat_tests:
        lines.append("## 4. Eşli Bootstrap Anlamlılık Testleri (n=5000)\n")
        lines.append("| Veri Seti | Karşılaştırma (A vs B) | k | Δ Macro-F1 (A-B) | %95 Güven Aralığı | p-değeri |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
        for st in stat_tests:
            lines.append(
                f"| `{st['dataset']}` | `{st['label']}` | `{st['k']}` | "
                f"{st['delta_macro_f1']:+.4f} | [{st['ci_95'][0]:+.4f}, {st['ci_95'][1]:+.4f}] | {st['p_value']:.4f} |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_learning_curves(
    summary_rows: list[dict[str, Any]],
    baselines: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Generate Macro-F1 vs few-shot k PNG plots for each dataset."""
    resolved_out = out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    datasets = sorted({r["dataset"] for r in summary_rows})
    created: list[Path] = []
    tfidf_map = baselines.get("tfidf", {})
    frozen_map = baselines.get("frozen", {})

    for ds in datasets:
        ds_rows = [
            r for r in summary_rows
            if r["dataset"] == ds and "modernbert" in r["model_id"].lower() and math.isclose(float(r["mlm_aux_weight"]), 0.0, abs_tol=1e-9)
        ]
        series: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in ds_rows:
            label = f"{r['method']} ({r['verbalizer_mode']})"
            series[label].append(r)

        def _k_sort(val: str) -> int:
            return 10**9 if val == "full" else int(val)

        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        all_ks = sorted({r["k"] for r in ds_rows}, key=_k_sort)
        k_to_x = {k_val: i for i, k_val in enumerate(all_ks)}

        for label, items in sorted(series.items()):
            items = sorted(items, key=lambda x: _k_sort(x["k"]))
            xs = [k_to_x[x["k"]] for x in items]
            ys = [x["test_macro_f1_mean"] for x in items]
            stds = [x["test_macro_f1_std"] for x in items]
            ax.plot(xs, ys, marker="o", linewidth=2, label=label)
            ax.fill_between(
                xs,
                [y - s for y, s in zip(ys, stds)],
                [y + s for y, s in zip(ys, stds)],
                alpha=0.15,
            )

        if (ds, "modernbert_tr") in frozen_map:
            fdata = frozen_map[(ds, "modernbert_tr")]
            f_xs, f_ys = [], []
            for k_val in all_ks:
                if k_val == "full" and fdata.get("full"):
                    f_xs.append(k_to_x[k_val])
                    f_ys.append(fdata["full"]["test"]["macro_f1"])
                elif k_val in fdata.get("few_shot", {}):
                    f_xs.append(k_to_x[k_val])
                    f_ys.append(fdata["few_shot"][k_val]["test_macro_f1_mean"])
            if f_xs:
                ax.plot(f_xs, f_ys, linestyle=":", marker="s", linewidth=2, color="black", label="Frozen ModernBERT-TR + L2")

        if ds in tfidf_map and "logreg" in tfidf_map[ds].get("full", {}):
            tf_f1 = tfidf_map[ds]["full"]["logreg"]["test"]["macro_f1"]
            ax.axhline(tf_f1, linestyle="--", linewidth=1.4, color="gray", label=f"TF-IDF Full ({tf_f1:.3f})")

        ax.set_xticks(list(range(len(all_ks))))
        ax.set_xticklabels(all_ks)
        ax.set_title(f"{ds} — Adil Öğrenme Eğrisi (ModernBERT-TR: Test Macro-F1)")
        ax.set_xlabel("Sınıf Başına Örnek Sayısı (k)")
        ax.set_ylabel("Test Macro-F1")
        ax.set_ylim(0.25, 0.95)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()

        safe_ds = re.sub(r"[^A-Za-z0-9_-]", "_", str(ds))
        out_file = (resolved_out / f"learning_curve_{safe_ds}.png").resolve()
        if not out_file.is_relative_to(resolved_out):
            raise ValueError(f"Unsafe plot path: {out_file}")
        fig.savefig(out_file, dpi=150)
        plt.close(fig)
        created.append(out_file)
    return created
