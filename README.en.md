# Turkish Stance Detection: *It's All in The [MASK]* Replication

👉 [Türkçe oku](README.md) · **English**

<p>
  <a href="https://github.com/diyak-firat/.github/blob/main/profile/README.en.md"><img height="20" src="https://img.shields.io/badge/D%C4%B0YAK-R%26D-E5533A?style=flat-square&labelColor=1E2142" alt="DİYAK R&D"></a>
  <a href="https://huggingface.co/fudiyak"><img height="20" src="https://img.shields.io/badge/Hugging%20Face-fudiyak-FFD21E?style=flat-square&labelColor=1E2142" alt="Hugging Face"></a>
  <a href="https://arxiv.org/abs/2502.03793"><img height="20" src="https://img.shields.io/badge/arXiv-2502.03793-b31b1b?style=flat-square&labelColor=1E2142" alt="arXiv"></a>
  <a href="requirements.txt"><img height="20" src="https://img.shields.io/badge/Python-3.11%2B-55586A?style=flat-square&labelColor=1E2142" alt="Python 3.11+"></a>
  <a href="LICENSE"><img height="20" src="https://img.shields.io/badge/License-MIT-55586A?style=flat-square&labelColor=1E2142" alt="License: MIT"></a>
  <a href="https://github.com/Mohammed-Darrige/all-in-the-mask-tr/actions/workflows/ci.yml"><img height="20" src="https://img.shields.io/github/actions/workflow/status/Mohammed-Darrige/all-in-the-mask-tr/ci.yml?branch=main&label=CI&style=flat-square&labelColor=1E2142" alt="CI"></a>
  <a href="https://sonarcloud.io/summary/new_code?id=Mohammed-Darrige_all-in-the-mask-tr"><img height="20" src="https://img.shields.io/sonar/quality_gate/Mohammed-Darrige_all-in-the-mask-tr?server=https%3A%2F%2Fsonarcloud.io&label=Quality%20Gate&style=flat-square&labelColor=1E2142" alt="Quality Gate"></a>
</p>

An independent Turkish replication and ablation study of **Answer Token Prediction (ATP)** from Clavié, Cooper & Warner (2025), [**It's All in The [MASK]**](https://arxiv.org/abs/2502.03793), evaluated on 3-class Turkish stance detection. Carried out alongside the Turkish technical summary I wrote for the [DİYAK R&D](https://github.com/diyak-firat/.github/blob/main/profile/README.en.md) paper series.

The original paper pre-tuned on 20M English FLAN examples. Without a 20M Turkish instruction corpus, I directly fine-tuned three pretrained Turkish encoder backbones (**ModernBERT-TR**, **TabiBERT**, **BERTurk**) from few-shot (`k=16..256`) to full-data regimes using `[MASK]` ATP and compared them against LR-tuned `[CLS]` and a fair `Prompted [CLS]` control.

## Experimental setup

![Experimental Setup: Classic CLS, Prompted CLS, and MASK ATP](assets/architecture_en.svg)

## Learning curves

**Wiki-Stance-TR** (71% unseen topics in test)

![Wiki-Stance-TR Learning Curve](assets/learning_curve_wiki_stance_tr_en.svg)

**PoliStance-TR** (6,056 train · 1,189 test)

![PoliStance-TR Learning Curve](assets/learning_curve_polistance_tr_en.svg)

## Main results (Test Macro-F1)

All scores are **3-seed or 5-seed means**.

### 1. `wiki_stance_tr` · ModernBERT-TR (`sil` / `kal` / `yorum`)

| Data | Classic `[CLS]` | Prompted `[CLS]` | `[MASK]` (A/B/C) | `[MASK]` (sil/kal/yorum) |
| :--- | :---: | :---: | :---: | :---: |
| `k=16` (5 seeds) | `0.457` | — | `0.466` | **`0.555`** |
| `k=32` (5 / 3 seeds) | `0.521` | `0.579` | **`0.596`** | `0.591` |
| `k=64` (3 seeds) | `0.609` | — | `0.623` | **`0.643`** |
| `k=128` (3 seeds) | `0.654` | — | `0.660` | **`0.704`** |
| Full (`655`, 3 seeds) | **`0.725`** | `0.707` | `0.713` | `0.720` |

### 2. Cross-backbone comparison · `wiki_stance_tr` (`BERTurk` & `TabiBERT`)

| Backbone | Regime | Classic `[CLS]` | `[MASK]` (A/B/C) | `[MASK]` (sil/kal/yorum) |
| :--- | :--- | :---: | :---: | :---: |
| `BERTurk` | `k=32` | `0.343` | `0.462` | **`0.593`** |
| `BERTurk` | Full (`655`) | `0.565` | `0.699` | **`0.730`** |
| `TabiBERT` | `k=32` | `0.518` | `0.493` | **`0.632`** |
| `TabiBERT` | Full (`655`) | `0.667` | `0.706` | **`0.714`** |

### 3. `polistance_tr` · ModernBERT-TR (`destek` / `karşı` / `nötr`)

| Regime | Classic `[CLS]` | Prompted `[CLS]` | `[MASK]` (word) | `[MASK]` + 20% Standard MLM |
| :--- | :---: | :---: | :---: | :---: |
| `k=32` (5 / 3 seeds) | `0.705` | `0.762` | `0.742` | **`0.770`** |
| Full (`6056`, 3 seeds) | `0.829` | `0.832` | `0.832` | **`0.836 ± 0.001`** |

*Note: `20% Standard MLM` (`mlm_aux_weight=0.2, mlm_mask_prob=0.15`) uses standard masked language modeling rather than the paper's accidental dummy `[MASK]` bug.*

## Key findings

- **`[MASK]` is far more stable in low-data regimes:** At `k=16` and `k=32`, `[MASK]` consistently outperforms `[CLS]` across all three backbones (`BERTurk k=32`: `0.343 → 0.593`).
- **Instruction text closes most of the gap:** Giving `[CLS]` the exact same Turkish task prompt lifts `k=32` from `0.521 → 0.579` on `wiki_stance_tr` and `0.705 → 0.762` on `polistance_tr`.
- **Both heads converge with full data:** With sufficient labeled examples, `[CLS]` and `[MASK]` match (`0.725` vs `0.720`).
- **Turkish subword tokenization matters:** `TabiBERT` splits `"nötr"` into two subword tokens, requiring single-token Turkish verbalizers (`evet / hayır / orta`).

## Pretrained checkpoints (Hugging Face)

The best validation Macro-F1 checkpoints (`seed=42`) for both benchmarks are published on [Hugging Face](https://huggingface.co/fudiyak) with exact test-score parity verified:

| Model | Dataset | Objective | Test Macro-F1 | Test Accuracy |
| :--- | :--- | :--- | :---: | :---: |
| [`fudiyak/modernbert-tr-polistance-atp`](https://huggingface.co/fudiyak/modernbert-tr-polistance-atp) | `PoliStance-TR` | `[MASK]` ATP + 20% MLM | **`0.8348`** | `0.8402` |
| [`fudiyak/berturk-wikistance-atp`](https://huggingface.co/fudiyak/berturk-wikistance-atp) | `Wiki-Stance-TR` | `[MASK]` ATP | **`0.7424`** | `0.7579` |

## Experimental protocol & verification

- **Fair baselines:** Separate learning-rate sweeps for `[CLS]` (`scripts/run_lr_sweep.py`), TF-IDF and frozen-embedding baselines, plus a `Prompted [CLS]` control to decouple prompt wording from the `[MASK]` head.
- **Data & leakage audit:** Exact train/eval deduplication (`scripts/prepare_data.py`), 5-fold topic-grouped CV, and 71% unseen-topic evaluation on `wiki_stance_tr`.
- **Subword contract tests:** Automated unit tests (`tests/test_pipeline.py`) that reject multi-token verbalizer splits on Turkish labels.
- **Multi-seed reporting:** All headline metrics are 3-to-5-seed means.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/prepare_data.py
pytest -v tests/test_pipeline.py
```

<details>
<summary>Docker and full experiment suite commands</summary>

```bash
# Run offline tests in Docker
docker build -t all-in-the-mask-tr .
docker run --rm all-in-the-mask-tr

# Run full experiment suite
python scripts/run_baseline.py --dataset all
python scripts/run_frozen_baseline.py --dataset all
python scripts/run_lr_sweep.py --dataset all
python scripts/run_experiment.py --suite wiki_all
python scripts/run_experiment.py --suite polistance_all
python scripts/summarize_results.py
```

</details>

Full technical report (TR): [`REPORT.md`](REPORT.md) · Summary tables (TR): [`results/summary_table.md`](results/summary_table.md) · Data policy (TR): [`data/README.md`](data/README.md)

## Author & Citation

- **Author:** Mohammed Darrige · Fırat University, [DİYAK R&D](https://github.com/diyak-firat) (`240291602@firat.edu.tr`)
- **Paper:** Clavié, Cooper & Warner (2025), *It's All in The [MASK]* (`arXiv:2502.03793`)
- **Datasets:** `wiki_stance_tr` ([copenlu/wiki-stance](https://huggingface.co/datasets/copenlu/wiki-stance)), `polistance_tr` ([ByUnal/polistance-tr](https://github.com/ByUnal/polistance-tr))
