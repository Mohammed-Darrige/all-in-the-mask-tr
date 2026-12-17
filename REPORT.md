# Türkçe Duruş Tespiti Üzerinde *"It's All in The [MASK]"* (ATP vs. Adil Rakipler) — Teknik Rapor

**Referans Çalışma:** Clavié, Cooper & Warner (2025), *"It's All in The [MASK]: Simple Instruction-Tuning Enables BERT-like Masked Language Models As Generative Classifiers"* ([arXiv:2502.03793](https://arxiv.org/abs/2502.03793))

---

## 1. Yönetici Özeti ve Temel Bulgular

Bu çalışma, `arXiv:2502.03793` makalesindeki **Answer Token Prediction (ATP)** yaklaşımını (encoder'a yeni `[CLS]` sınıflandırma kafası takmak yerine ön-eğitimli MLM `[MASK]` başlığıyla tek-token cevap tahmini) **Türkçe Duruş Tespiti (3 sınıf)** probleminde sıfır-hile (*zero-strawman*) protokolüyle test eder.

Toplam **204 GPU eğitim koşusu** (Kaggle 2×Tesla T4, FP16), **4 donmuş embedding sondası** ve **4 ayarlı TF-IDF tabanı** sonucunda öne çıkan 5 bulgu:

1. **Az Veride (`k=16, 32`) `[MASK]` ATP, Standart `[CLS]`'yi Geçiyor:**
   - `wiki_stance_tr` (`k=32`, 5 tohum ortalaması): `ModernBERT-TR` `ATP(word_tr)` **`0.5910 ± 0.0497`** vs. `[CLS]` `0.5206 ± 0.1232` (tek tohum `seed=42` eşli bootstrap: `Δ = +0.2477, p = 0.0000`). `BERTurk` üzerinde `[CLS]` bazı tohumlarda çökerken (`0.3428 ± 0.1783`), `ATP(word_tr)` kararlı kaldı (`0.5928 ± 0.0518`).
   - `polistance_tr`: `ModernBERT-TR` `ATP(word_tr)` 5 tohum ortalaması `k=16`'da **`0.7046`** vs. `0.6616`, `k=32`'de **`0.7424`** vs. `0.7053` (`seed=42` eşli bootstrap `k=32`: `Δ = +0.0665, p = 0.0000`).
2. **Ancak Girdi Eşitleme (`prompted_cls`) Kazancın Önemli Kısmını Açıklıyor (Dürüst Ablasyon):**
   - `[CLS]` modeline ATP ile aynı Türkçe talimat öneki verildiğinde (`prompted_cls`), `polistance_tr` (`k=32`) skoru `0.7053 → 0.7616` (seed=42 `Δ = +0.0559, p = 0.0000`), `wiki_stance_tr` (`k=32`) skoru `0.5206 → 0.5791` düzeyine sıçradı. Yani az-veri avantajının bir bölümü MLM başlığından değil, **görev tanımının metne açık talimat olarak verilmesinden** kaynaklanmaktadır.
3. **Tam Veride (`full`) `[CLS]` ve ATP Yakınsıyor:**
   - `wiki_stance_tr` (`full`): `CLS` (`0.7248 ± 0.0353`) ile `ATP(word_tr)` (`0.7204 ± 0.0493`) arasında anlamlı fark yoktur (`p = 0.5200`).
   - `polistance_tr` (`full`): `CLS` (`0.8290 ± 0.0032`) ile `ATP(word_tr)` (`0.8316 ± 0.0026`) istatistiksel olarak eşittir (`p = 0.8748`).
4. **Donmuş `BERTurk` Embedding + L2 LogReg Güçlü Bir Rakip:**
   - Hiç ağırlık güncellemeden donmuş `BERTurk` ortalama havuzlama + ayarlı L2 `LogisticRegression`, `polistance_tr` `k=16` (`0.7064 ± 0.0234`) ve `k=32` (`0.7227 ± 0.0093`) rejimlerinde ince ayarlı `ModernBERT-TR [CLS]`'yi (`0.6616` / `0.7053`) geçmiştir.
5. **%80 ATP + %20 Standart MLM Yardımcı Kaybı ve Anlamlı Türkçe Verbalizer:**
   - `polistance_tr` üzerinde `%20` standart maskeli dil modeli kaybı (`mlm_aux_weight=0.2, mlm_mask_prob=0.15`, makaledeki sahte `[MASK]` hatasından farklı olarak) eklemek `k=32`'de varyansı 4 kat düşürüp ortalamayı `0.7424 ± 0.0447 → 0.7698 ± 0.0105`'e, tam veride ise çalışmanın en yüksek skoru olan **`0.8361 ± 0.0011`** (`Acc = 0.8424`) düzeyine çıkarmıştır.
   - `TabiBERT` ve `BERTurk`'te anlamlı Türkçe kelimeler (`sil/kal/yorum`), keyfî harf etiketlerine (`A/B/C`) kıyasla `k=32`'de **+13 puan** avantaj sağlamıştır (`0.6321` vs. `0.4932`; `0.5928` vs. `0.4616`).

---

## 2. Veri Setleri, Temizlik ve Dürüst Sınırlılıklar

| Veri Seti | Train | Val | Test | Sınıflar | Sızıntı (`train∩eval`) | Rolü ve Sınırlılık |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`wiki_stance_tr`** | 655 | 44 | 190 | `delete`, `keep`, `comment` | **0** | **Birincil bilimsel görev:** Doğal Türkçe Vikipedi silme tartışmaları (ort. 43–52 kelime), açık `topic` sütunu. Testin **%71,05'i (135/190)** eğitimde görülmemiş konulardır. 21 `merge` ve 20 `<4 kelime` çöp satır çıkarılmış, `--Kullanıcı:` imzaları temizlenmiştir. |
| **`polistance_tr`** | 6.056 | 674 | 1.189 | `favor`, `against`, `neutral` | **0** | **İkincil ölçek/güç görevi:** 1.189 test örneğiyle dar güven aralığı (±%2,5). **Açık sınırlılık:** Orijinal veri setinde noktalama, büyük harf ve `@mention` hedef bilgisi silindiği için görev *"hedefsiz siyasi duruş/ton sınıflandırması"* niteliğindedir. |

`wiki_stance_tr` doğrulama (`val`) seti yalnızca 44 satır olduğu için tüm LR ve `C` seçimleri `train + val` (699 satır) üzerinde **`topic` gruplu 5-Katlı `StratifiedGroupKFold`** ile yapılmış, `test` seti (190 satır) seçim sürecinden tamamen izole tutulmuştur.

---

## 3. Adil Deney Protokolü (Sıfır-Strawman Önlemleri)
- **Val/CV Tabanlı LR Seçimi (`results/best_lrs.json`):** `[CLS]` için `{3e-5, 5e-5, 8e-5}`, `[MASK]` ATP için `{2e-5, 3e-5, 5e-5}` taranmıştır. `wiki_stance_tr` üzerinde `ModernBERT-TR [CLS]` `8e-5` ile `0.6906` elde ederken `3e-5` ile `0.6500`'da kalmıştır; bu durum sabit LR seçiminin `[CLS]`'yi haksız yere zayıflatacağını kanıtlamıştır.
- **Minimum Gradyan Adımı Tabanı:** `k <= 32` için `batch_size=2, grad_accum=1` ve en az `120` optimizer adımı zorunlu kılınarak rastgele başlatılan `[CLS]` kafasının yetersiz adımda kalması engellenmiştir.
- **Tek-Token Verbalizer Koruması:** `resolve_verbalizer_ids` bağlam içi tokenizasyonu doğrular. Örneğin `boun-tabilab/TabiBERT` Byte-level BPE'sinde `' nötr'` (`['ĠnÃ¶', 'tr']`) 2 tokene bölünürken, `sil / kal / yorum` her üç omurgada da (`ModernBERT-TR`, `TabiBERT`, `BERTurk`) tam 1 tokendir.

---

## 4. Deney Sonuçları

### 4.1. Klasik Tabanlar (TF-IDF Kill-Gate & Donmuş Embedding Sondası)
| Veri Seti | Yöntem | En İyi `C` | `k=16` F1 | `k=32` F1 | `full` Macro-F1 | Kill-Gate (<=0.85) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `wiki_stance_tr` | TF-IDF + `LogisticRegression` | 3.0 | — | — | **0.7164** (Acc 0.7263) | GEÇTİ |
| `wiki_stance_tr` | TF-IDF + `LinearSVC` | 1.0 | — | — | **0.7060** (Acc 0.7211) | GEÇTİ |
| `wiki_stance_tr` | Donmuş `BERTurk` + L2 LogReg | — | 0.5031 ± 0.0114 | 0.5585 ± 0.0528 | **0.6790** | — |
| `wiki_stance_tr` | Donmuş `ModernBERT-TR` + L2 | — | 0.4538 ± 0.0426 | 0.5066 ± 0.0546 | **0.6388** | — |
| `polistance_tr` | TF-IDF + `LogisticRegression` | 10.0 | — | — | **0.7499** (Acc 0.7595) | GEÇTİ |
| `polistance_tr` | TF-IDF + `LinearSVC` | 0.1 | — | — | **0.7495** (Acc 0.7578) | GEÇTİ |
| `polistance_tr` | Donmuş `BERTurk` + L2 LogReg | — | **0.7064 ± 0.0234** | **0.7227 ± 0.0093** | **0.8052** | — |
| `polistance_tr` | Donmuş `ModernBERT-TR` + L2 | — | 0.6389 ± 0.0215 | 0.6758 ± 0.0104 | **0.7717** | — |

### 4.2. Ana Öğrenme Eğrisi (`ModernBERT-TR`: Test Macro-F1 Ort ± Std)
| Veri Seti | `k` | `CLS` | `Prompted-CLS` | `ATP (letter)` | `ATP (word_tr)` | `ATP (word_tr) + %20 MLM` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `wiki_stance_tr` | `16` (5 seed) | 0.4566 ± 0.0818 | — | 0.4656 ± 0.0592 | **0.5551 ± 0.0411** | — |
| `wiki_stance_tr` | `32` (5/3 seed) | 0.5206 ± 0.1232 | 0.5791 ± 0.0772 | **0.5958 ± 0.0655** | 0.5910 ± 0.0497 | 0.5934 ± 0.0609 |
| `wiki_stance_tr` | `64` (3 seed) | 0.6091 ± 0.0309 | — | 0.6229 ± 0.0129 | **0.6428 ± 0.0512** | — |
| `wiki_stance_tr` | `128` (3 seed) | 0.6540 ± 0.0216 | — | 0.6597 ± 0.0115 | **0.7035 ± 0.0260** | — |
| `wiki_stance_tr` | `full` (3 seed) | **0.7248 ± 0.0353** | 0.7072 ± 0.0172 | 0.7128 ± 0.0347 | 0.7204 ± 0.0493 | 0.7222 ± 0.0418 |
| `polistance_tr` | `16` (5 seed) | 0.6616 ± 0.0320 | — | 0.6795 ± 0.0434 | **0.7046 ± 0.0321** | — |
| `polistance_tr` | `32` (5/3 seed) | 0.7053 ± 0.0168 | 0.7616 ± 0.0044 | 0.7498 ± 0.0104 | 0.7424 ± 0.0447 | **0.7698 ± 0.0105** |
| `polistance_tr` | `64` (3 seed) | 0.7398 ± 0.0139 | — | 0.7146 ± 0.0502 | **0.7494 ± 0.0062** | — |
| `polistance_tr` | `128` (3 seed) | 0.7616 ± 0.0085 | — | 0.7595 ± 0.0125 | **0.7771 ± 0.0149** | — |
| `polistance_tr` | `256` (3 seed) | 0.7843 ± 0.0070 | — | 0.7919 ± 0.0060 | **0.7960 ± 0.0038** | — |
| `polistance_tr` | `full` (3 seed) | 0.8290 ± 0.0032 | 0.8318 ± 0.0077 | 0.8285 ± 0.0077 | 0.8316 ± 0.0026 | **0.8361 ± 0.0011** |

### 4.3. Omurga Karşılaştırması (`TabiBERT` ve `BERTurk`)
- **`wiki_stance_tr` (`k=32` / `full`):**
  - `TabiBERT`: `CLS` `0.5184` / `0.6669` vs. `ATP(word_tr)` **`0.6321`** / **`0.7142`** (Unseen-Topic F1: `0.6819` vs. `0.6397`).
  - `BERTurk`: `CLS` `0.3428` / `0.5651` vs. `ATP(word_tr)` **`0.5928`** / **`0.7303`** (tüm `wiki_stance_tr` koşularının en yüksek ortalaması!).
- **`polistance_tr` (`k=32` / `full`):**
  - `BERTurk`: `CLS` `0.7388` / `0.8124` vs. `ATP(word_tr)` **`0.7461`** / **`0.8251`**.

### 4.4. Eşli Bootstrap Anlamlılık Testleri (Seed=42, n=5000)
- `wiki_stance_tr` `k=32`: `ATP(word_tr)` vs. `CLS` **Δ = +0.2477** (`[%95 GA: +0.1642, +0.3295]`, `p = 0.0000`, anlamlı); `Prompted-CLS` vs. `CLS` **Δ = +0.1555** (`p = 0.0008`, anlamlı).
- `polistance_tr` `k=32`: `ATP(word_tr)` vs. `CLS` **Δ = +0.0665** (`[%95 GA: +0.0424, +0.0912]`, `p = 0.0000`, anlamlı); `Prompted-CLS` vs. `CLS` **Δ = +0.0559** (`p = 0.0000`, anlamlı).
- `full` veri (her iki veri seti): `ATP(word_tr)` vs. `CLS` farkları anlamlı değildir (`wiki_stance_tr`: `Δ = -0.0227, p = 0.5200`; `polistance_tr`: `Δ = +0.0013, p = 0.8748`).

---

## 5. Zero-Shot Ön-Olasılık Sapması (*Prior Bias*) ve Üretken Tutarlılık
- **Zero-Shot Prior Sapması:** İnce ayar öncesinde modeller boş şablonda `[MASK]` konumuna güçlü bir önyargı taşır (`ModernBERT-TR` `polistance_tr`: `P_prior(destek)=0.8276`, `P_prior(karşı)=0.0569`; `BERTurk` `wiki_stance_tr`: `P_prior(yorum)=0.9478`, `P_prior(kal)=0.0144`).
- **Contextual Prior Calibration Etkisi (`logit - prior_logit`):** Zero-shot aşamasında kalibrasyon tüm `word_tr` kurulumlarını ciddi biçimde iyileştirmiştir:
  - `wiki_stance_tr`: `ModernBERT-TR` `0.2107 → 0.3492`, `TabiBERT` `0.2866 → 0.3796`, `BERTurk` `0.1491 → 0.3419`.
  - `polistance_tr`: `ModernBERT-TR` `0.2201 → 0.2749`, `BERTurk` `0.1899 → 0.3024`.
- **Eğitim Sonrası Üretken Tutarlılık:** İnce ayar sonrası kısıtsız tam sözlükten yapılan argmax tahminlerinin büyük çoğunluğu (`in_verbalizer_rate`: tüm koşularda **%95,79–%100,0**, `word_tr` min **%99,41**, `full` rejimde tüm modellerde **%100,0**) doğrudan geçerli 3 verbalizer tokenından birine düşmüş ve kısıtsız *exact-match* doğruluğu kısıtlı sınıflandırmayla neredeyse birebir örtüşmüştür.

---

## 6. Gerçek Türkçe Hata Analizi (`results/error_analysis_samples.json`)
- **ATP'nin Kazandığı Örnekler:** `wiki_stance_tr` üzerinde *"yorum yapmadan önce VP:MÜZİK sayfalarını okumanızı..."* veya *"Lütfen Bakınız, Vikipedi:Doğrulanabilirlik"* gibi karar bildirmeyen prosedürel uyarıları `[CLS]` yanlışlıkla `keep`/`delete` olarak etiketlerken `ATP(word_tr)` doğru biçimde `comment` olarak yakalamıştır. `polistance_tr` üzerinde *"efendim bir ajans kursanız halktanda destek isteyerek güzel olmazmı"* gibi soru formundaki destek ifadelerinde `[CLS]` `neutral` derken ATP `favor` demiştir.
- **`[CLS]`'nin Kazandığı Örnekler:** `wiki_stance_tr`'de `ATP(word_tr)` uzun tartışmalarda *"silinsin demek yanlış olur"* veya *"hızlı silinsin kullanıldığında..."* gibi zıt yöne atıf yapan cümlelerde zaman zaman `comment` sınıfına kaçmıştır. `polistance_tr`'de ise *"allah rızası için artık af verin..."* gibi talep cümlelerini `[CLS]` `against`, ATP `neutral` tahmin etmiştir.
- **İkisinin de Yanıldığı Zor Örnekler:** İroni ve bağlam dışı kısa politik göndermeler (*"bir gece ansızın kaçacaksın"*, *"selanikden yola çıkan harekat ordusunda..."*) ile Vikipedi kurallarına atıf yapan karmaşık silme gerekçeleri her iki modeli de zorlamıştır.

---

## 7. Donanım ve Maliyet Profili
- Tüm 204 eğitim koşusu Kaggle Tesla T4 (16 GB) üzerinde FP16 (`select_amp_dtype` otomatik seçimi) ile tek bir OOM hatası olmadan tamamlanmıştır.
- Zirve VRAM kullanımı: standart ATP ve `[CLS]` koşularında **2.1–5.2 GB** (yalnızca `wiki_stance_tr` `full` `%20 MLM` aux çift ileri geçişinde **7.9 GB**). Yani standart ATP ve `[CLS]` tekil koşuları yereldeki **4 GB VRAM RTX 3050** kartında `gradient_checkpointing: true` ve `batch_size=2` ile de birebir tekrarlanabilir durumdadır.
