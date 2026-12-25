# Türkçe Duruş Tespiti: *It's All in The [MASK]* Tekrar Deneyi

**Türkçe** · 👉 [Read in English](README.en.md)

<p>
  <a href="https://github.com/diyak-firat"><img height="20" src="https://img.shields.io/badge/D%C4%B0YAK-AR--GE-E5533A?style=flat-square&labelColor=1E2142" alt="DİYAK AR-GE"></a>
  <a href="https://huggingface.co/fudiyak"><img height="20" src="https://img.shields.io/badge/Hugging%20Face-fudiyak-FFD21E?style=flat-square&labelColor=1E2142" alt="Hugging Face"></a>
  <a href="https://arxiv.org/abs/2502.03793"><img height="20" src="https://img.shields.io/badge/arXiv-2502.03793-b31b1b?style=flat-square&labelColor=1E2142" alt="arXiv"></a>
  <a href="requirements.txt"><img height="20" src="https://img.shields.io/badge/Python-3.11%2B-55586A?style=flat-square&labelColor=1E2142" alt="Python 3.11+"></a>
  <a href="LICENSE"><img height="20" src="https://img.shields.io/badge/License-MIT-55586A?style=flat-square&labelColor=1E2142" alt="License: MIT"></a>
  <a href="https://github.com/Mohammed-Darrige/all-in-the-mask-tr/actions/workflows/ci.yml"><img height="20" src="https://img.shields.io/github/actions/workflow/status/Mohammed-Darrige/all-in-the-mask-tr/ci.yml?branch=main&label=CI&style=flat-square&labelColor=1E2142" alt="CI"></a>
  <a href="https://sonarcloud.io/summary/new_code?id=Mohammed-Darrige_all-in-the-mask-tr"><img height="20" src="https://img.shields.io/sonar/quality_gate/Mohammed-Darrige_all-in-the-mask-tr?server=https%3A%2F%2Fsonarcloud.io&label=Quality%20Gate&style=flat-square&labelColor=1E2142" alt="Quality Gate"></a>
</p>

Clavié, Cooper ve Warner (2025) tarafından yayımlanan [**It's All in The [MASK]**](https://arxiv.org/abs/2502.03793) çalışmasındaki **Cevap Tokenı Tahmini (ATP)** yönteminin Türkçe duruş tespiti üzerindeki deneysel incelemesi ve ablasyonları. Çalışmayı [DİYAK AR-GE](https://github.com/diyak-firat) makale inceleme serisi için hazırladığım eleştirel Türkçe özetle birlikte yürüttüm.

Orijinal makale 20 milyon İngilizce örnekle talimat ön-eğitimi yapmıştı. Burada Türkçe için 20M'luk bir küme olmadan üç hazır Türkçe encoder omurgasını (**ModernBERT-TR**, **TabiBERT**, **BERTurk**) doğrudan `[MASK]` başlığıyla az veriden (`k=16..256`) tam veriye ince ayarladım ve adil `Talimatlı [CLS]` kontrolüyle kıyasladım.

## Deney kurgusu

![Deney Kurgusu: Klasik CLS, Talimatlı CLS ve MASK ATP](assets/architecture.svg)

## Öğrenme eğrileri

**Wiki-Stance-TR** (test örneklerinin %71'i eğitimde görülmemiş konulardan gelir)

![Wiki-Stance-TR Öğrenme Eğrisi](assets/learning_curve_wiki_stance_tr.svg)

**PoliStance-TR** (6.056 eğitim · 1.189 test)

![PoliStance-TR Öğrenme Eğrisi](assets/learning_curve_polistance_tr.svg)

## Ana sonuçlar (Test Macro-F1)

Tüm değerler **3 veya 5 rastgele tohum ortalamasıdır**.

### 1. `wiki_stance_tr` · ModernBERT-TR (`sil` / `kal` / `yorum`)

| Veri | Klasik `[CLS]` | Talimatlı `[CLS]` | `[MASK]` (A/B/C) | `[MASK]` (sil/kal/yorum) |
| :--- | :---: | :---: | :---: | :---: |
| `k=16` (5 tohum) | `0.457` | — | `0.466` | **`0.555`** |
| `k=32` (5 / 3 tohum) | `0.521` | `0.579` | **`0.596`** | `0.591` |
| `k=64` (3 tohum) | `0.609` | — | `0.623` | **`0.643`** |
| `k=128` (3 tohum) | `0.654` | — | `0.660` | **`0.704`** |
| Tam (`655`, 3 tohum) | **`0.725`** | `0.707` | `0.713` | `0.720` |

### 2. Omurga kıyası · `wiki_stance_tr` (`BERTurk` & `TabiBERT`)

| Omurga | Rejim | Klasik `[CLS]` | `[MASK]` (A/B/C) | `[MASK]` (sil/kal/yorum) |
| :--- | :--- | :---: | :---: | :---: |
| `BERTurk` | `k=32` | `0.343` | `0.462` | **`0.593`** |
| `BERTurk` | Tam (`655`) | `0.565` | `0.699` | **`0.730`** |
| `TabiBERT` | `k=32` | `0.518` | `0.493` | **`0.632`** |
| `TabiBERT` | Tam (`655`) | `0.667` | `0.706` | **`0.714`** |

### 3. `polistance_tr` · ModernBERT-TR (`destek` / `karşı` / `nötr`)

| Rejim | Klasik `[CLS]` | Talimatlı `[CLS]` | `[MASK]` (kelime) | `[MASK]` + %20 Normal MLM |
| :--- | :---: | :---: | :---: | :---: |
| `k=32` (5 / 3 tohum) | `0.705` | `0.762` | `0.742` | **`0.770`** |
| Tam (`6056`, 3 tohum) | `0.829` | `0.832` | `0.832` | **`0.836 ± 0.001`** |

*Not: Buradaki `%20 Normal MLM` ek kaybı (`mlm_aux_weight=0.2, mlm_mask_prob=0.15`), makaledeki sahte `[MASK]` hatası değil standart maskeli dil modeli kaybıdır.*

## 4 net bulgu

- **Az veride `[MASK]` daha kararlı:** `k=16` ve `k=32` rejimlerinde üç omurgada da klasik `[CLS]`'yi geçti (`BERTurk k=32`: `0.343 → 0.593`).
- **Talimat tek başına açığı daraltıyor:** Klasik `[CLS]`'ye aynı Türkçe görev cümlesi verilince `k=32` skoru `0.521 → 0.579` (`wiki_stance_tr`) ve `0.705 → 0.762` (`polistance_tr`) oldu.
- **Bol veride fark kapanıyor:** Tam veride iki başlık birbirini yakalıyor (`0.725` ve `0.720`).
- **Türkçe parçalayıcı kontrolü şart:** `TabiBERT`'te `"nötr"` iki parçaya bölündüğü için tek tokenlı karşılıklar (`evet / hayır / orta`) seçilmek zorunda kalındı.

## Eğitilmiş modeller (Hugging Face)

İki veri kümesinde en yüksek doğrulama Macro-F1 skorunu veren şampiyon ağırlıklar (`seed=42`) birebir test paritesi doğrulanarak [Hugging Face](https://huggingface.co/fudiyak) üzerinde yayımlandı:

| Model | Veri Kümesi | Yöntem | Test Macro-F1 | Test Doğruluğu |
| :--- | :--- | :--- | :---: | :---: |
| [`fudiyak/modernbert-tr-polistance-atp`](https://huggingface.co/fudiyak/modernbert-tr-polistance-atp) | `PoliStance-TR` | `[MASK]` ATP + %20 MLM | **`0.8348`** | `0.8402` |
| [`fudiyak/berturk-wikistance-atp`](https://huggingface.co/fudiyak/berturk-wikistance-atp) | `Wiki-Stance-TR` | `[MASK]` ATP | **`0.7424`** | `0.7579` |

## Deney protokolü ve doğrulama

- **Adil tabanlar:** Klasik `[CLS]` için ayrı öğrenme oranı taraması (`scripts/run_lr_sweep.py`), TF-IDF ve donmuş embedding tabanları, ayrıca girdi etkisini başlık etkisinden ayıran `Talimatlı [CLS]` kontrolü.
- **Veri ve sızıntı denetimi:** Eğitim-test tekilleştirme (`scripts/prepare_data.py`), `wiki_stance_tr` üzerinde 5-katlı konu-gruplu doğrulama ve `%71` görülmemiş konu testi.
- **Parçalayıcı sözleşmesi:** Türkçe etiketlerde çok-tokenlı bölünmeyi reddeden otomatik birim testleri (`tests/test_pipeline.py`).
- **Çoklu tohum raporlaması:** Ana tabloların tamamı 3 veya 5 rastgele başlangıç ortalamasıdır.

## Hızlı çalıştır

```bash
pip install -r requirements.txt
python scripts/prepare_data.py
pytest -v tests/test_pipeline.py
```

<details>
<summary>Docker ve tüm deney matrisini çalıştırma komutları</summary>

```bash
# Çevrimdışı testleri Docker içinde çalıştır
docker build -t all-in-the-mask-tr .
docker run --rm all-in-the-mask-tr

# Tüm deney matrisini yeniden çalıştır
python scripts/run_baseline.py --dataset all
python scripts/run_frozen_baseline.py --dataset all
python scripts/run_lr_sweep.py --dataset all
python scripts/run_experiment.py --suite wiki_all
python scripts/run_experiment.py --suite polistance_all
python scripts/summarize_results.py
```

</details>

Ayrıntılı teknik rapor: [`REPORT.md`](REPORT.md) · Tüm tablolar: [`results/summary_table.md`](results/summary_table.md) · Veri politikası: [`data/README.md`](data/README.md)

## Yazar ve atıf

- **Deneyi Yürüten:** Mohammed Darrige · Fırat Üniversitesi, [DİYAK AR-GE](https://github.com/diyak-firat) (`240291602@firat.edu.tr`)
- **İncelenen Makale:** Clavié, Cooper & Warner (2025), *It's All in The [MASK]* (`arXiv:2502.03793`)
- **Veri Setleri:** `wiki_stance_tr` ([copenlu/wiki-stance](https://huggingface.co/datasets/copenlu/wiki-stance)), `polistance_tr` ([ByUnal/polistance-tr](https://github.com/ByUnal/polistance-tr))
