# Deney Sonuç Özeti (Sertleştirilmiş Protokol: ATP vs. Adil Rakipler)

## 1. TF-IDF Kill-Gate Taban Sonuçları

| Veri Seti | Sınıflandırıcı | En İyi C | Tam Veri Macro-F1 | Doğruluk | Kill-Gate (<=0.85) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `polistance_tr` | `logreg` | 10.0 | 0.7499 | 0.7595 | GEÇTİ |
| `polistance_tr` | `linearsvc` | 0.1 | 0.7495 | 0.7578 | GEÇTİ |
| `wiki_stance_tr` | `logreg` | 3.0 | 0.7164 | 0.7263 | GEÇTİ |
| `wiki_stance_tr` | `linearsvc` | 1.0 | 0.7060 | 0.7211 | GEÇTİ |

## 2. Donmuş Encoder Embedding + Ayarlı L2 LogReg (Linear Probe)

| Veri Seti | Omurga | k | Test Macro-F1 (Ort ± Std) |
| :--- | :--- | :---: | :---: |
| `polistance_tr` | `berturk` | `16` | 0.7064 ± 0.0234 |
| `polistance_tr` | `berturk` | `32` | 0.7227 ± 0.0093 |
| `polistance_tr` | `berturk` | `64` | 0.7408 ± 0.0031 |
| `polistance_tr` | `berturk` | `128` | 0.7676 ± 0.0034 |
| `polistance_tr` | `berturk` | `256` | 0.7744 ± 0.0052 |
| `polistance_tr` | `berturk` | `full` | 0.8052 |
| `polistance_tr` | `modernbert_tr` | `16` | 0.6389 ± 0.0215 |
| `polistance_tr` | `modernbert_tr` | `32` | 0.6758 ± 0.0104 |
| `polistance_tr` | `modernbert_tr` | `64` | 0.7052 ± 0.0050 |
| `polistance_tr` | `modernbert_tr` | `128` | 0.7325 ± 0.0121 |
| `polistance_tr` | `modernbert_tr` | `256` | 0.7549 ± 0.0072 |
| `polistance_tr` | `modernbert_tr` | `full` | 0.7717 |
| `wiki_stance_tr` | `berturk` | `16` | 0.5031 ± 0.0114 |
| `wiki_stance_tr` | `berturk` | `32` | 0.5585 ± 0.0528 |
| `wiki_stance_tr` | `berturk` | `64` | 0.6051 ± 0.0295 |
| `wiki_stance_tr` | `berturk` | `128` | 0.6471 ± 0.0344 |
| `wiki_stance_tr` | `berturk` | `full` | 0.6790 |
| `wiki_stance_tr` | `modernbert_tr` | `16` | 0.4538 ± 0.0426 |
| `wiki_stance_tr` | `modernbert_tr` | `32` | 0.5066 ± 0.0546 |
| `wiki_stance_tr` | `modernbert_tr` | `64` | 0.5512 ± 0.0269 |
| `wiki_stance_tr` | `modernbert_tr` | `128` | 0.6292 ± 0.0136 |
| `wiki_stance_tr` | `modernbert_tr` | `full` | 0.6388 |

## 3. İnce Ayarlı Model Karşılaştırma Tablosu

| Veri Seti | Omurga | Yöntem | Verbalizer | MLM Aux | k | Seed | Test Macro-F1 | Test Acc | Unseen-Topic F1 | Max VRAM (MB) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `polistance_tr` | `bert-base-turkish-cased` | `atp` | `word_tr` | 0.0 | `32` | 3 | 0.7461 ± 0.0013 | 0.7508 | — | 2149.1 |
| `polistance_tr` | `bert-base-turkish-cased` | `atp` | `word_tr` | 0.0 | `full` | 3 | 0.8251 ± 0.0012 | 0.8304 | — | 2498.2 |
| `polistance_tr` | `bert-base-turkish-cased` | `cls` | `cls` | 0.0 | `32` | 3 | 0.7388 ± 0.0147 | 0.7438 | — | 2134.2 |
| `polistance_tr` | `bert-base-turkish-cased` | `cls` | `cls` | 0.0 | `full` | 3 | 0.8124 ± 0.0132 | 0.8172 | — | 2165.8 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `128` | 3 | 0.7595 ± 0.0125 | 0.7628 | — | 3385.7 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `16` | 5 | 0.6795 ± 0.0434 | 0.6890 | — | 2965.6 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `256` | 3 | 0.7919 ± 0.0060 | 0.8010 | — | 3394.0 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `32` | 5 | 0.7498 ± 0.0104 | 0.7554 | — | 2967.6 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `64` | 3 | 0.7146 ± 0.0502 | 0.7222 | — | 3388.2 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `full` | 3 | 0.8285 ± 0.0077 | 0.8343 | — | 3570.0 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `128` | 3 | 0.7771 ± 0.0149 | 0.7830 | — | 3275.6 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `16` | 5 | 0.7046 ± 0.0321 | 0.7141 | — | 2969.4 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `256` | 3 | 0.7960 ± 0.0038 | 0.8035 | — | 3287.4 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `32` | 5 | 0.7424 ± 0.0447 | 0.7494 | — | 2969.6 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `64` | 3 | 0.7494 ± 0.0062 | 0.7547 | — | 3265.2 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `full` | 3 | 0.8316 ± 0.0026 | 0.8368 | — | 3456.3 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.2 | `32` | 3 | 0.7698 ± 0.0105 | 0.7749 | — | 2947.4 |
| `polistance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.2 | `full` | 3 | 0.8361 ± 0.0011 | 0.8424 | — | 4860.7 |
| `polistance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `128` | 3 | 0.7616 ± 0.0085 | 0.7653 | — | 2971.2 |
| `polistance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `16` | 5 | 0.6616 ± 0.0320 | 0.6690 | — | 2959.8 |
| `polistance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `256` | 3 | 0.7843 ± 0.0070 | 0.7892 | — | 2962.4 |
| `polistance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `32` | 5 | 0.7053 ± 0.0168 | 0.7110 | — | 2959.8 |
| `polistance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `64` | 3 | 0.7398 ± 0.0139 | 0.7440 | — | 2962.8 |
| `polistance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `full` | 3 | 0.8290 ± 0.0032 | 0.8354 | — | 2969.6 |
| `polistance_tr` | `modernbert-tr-base` | `prompted_cls` | `prompted_cls` | 0.0 | `32` | 3 | 0.7616 ± 0.0044 | 0.7676 | — | 2959.8 |
| `polistance_tr` | `modernbert-tr-base` | `prompted_cls` | `prompted_cls` | 0.0 | `full` | 3 | 0.8318 ± 0.0077 | 0.8388 | — | 2980.3 |
| `wiki_stance_tr` | `TabiBERT` | `atp` | `letter` | 0.0 | `128` | 3 | 0.6421 ± 0.0053 | 0.6509 | 0.6095 | 5213.4 |
| `wiki_stance_tr` | `TabiBERT` | `atp` | `letter` | 0.0 | `32` | 3 | 0.4932 ± 0.0912 | 0.5106 | 0.4858 | 3024.1 |
| `wiki_stance_tr` | `TabiBERT` | `atp` | `letter` | 0.0 | `full` | 3 | 0.7064 ± 0.0094 | 0.7245 | 0.6678 | 5204.3 |
| `wiki_stance_tr` | `TabiBERT` | `atp` | `word_tr` | 0.0 | `128` | 3 | 0.7026 ± 0.0391 | 0.7175 | 0.6727 | 5207.5 |
| `wiki_stance_tr` | `TabiBERT` | `atp` | `word_tr` | 0.0 | `32` | 3 | 0.6321 ± 0.0327 | 0.6474 | 0.6199 | 3015.3 |
| `wiki_stance_tr` | `TabiBERT` | `atp` | `word_tr` | 0.0 | `full` | 3 | 0.7142 ± 0.0459 | 0.7333 | 0.6819 | 5214.6 |
| `wiki_stance_tr` | `TabiBERT` | `cls` | `cls` | 0.0 | `128` | 3 | 0.6221 ± 0.0198 | 0.6386 | 0.5860 | 4504.8 |
| `wiki_stance_tr` | `TabiBERT` | `cls` | `cls` | 0.0 | `32` | 3 | 0.5184 ± 0.0941 | 0.5544 | 0.5055 | 2971.8 |
| `wiki_stance_tr` | `TabiBERT` | `cls` | `cls` | 0.0 | `full` | 3 | 0.6669 ± 0.0250 | 0.6859 | 0.6397 | 4508.9 |
| `wiki_stance_tr` | `bert-base-turkish-cased` | `atp` | `letter` | 0.0 | `32` | 3 | 0.4616 ± 0.0776 | 0.4807 | 0.4565 | 2190.8 |
| `wiki_stance_tr` | `bert-base-turkish-cased` | `atp` | `letter` | 0.0 | `full` | 3 | 0.6992 ± 0.0130 | 0.7211 | 0.6763 | 3665.5 |
| `wiki_stance_tr` | `bert-base-turkish-cased` | `atp` | `word_tr` | 0.0 | `32` | 3 | 0.5928 ± 0.0518 | 0.6088 | 0.5827 | 2189.1 |
| `wiki_stance_tr` | `bert-base-turkish-cased` | `atp` | `word_tr` | 0.0 | `full` | 3 | 0.7303 ± 0.0115 | 0.7439 | 0.6937 | 3665.4 |
| `wiki_stance_tr` | `bert-base-turkish-cased` | `cls` | `cls` | 0.0 | `32` | 3 | 0.3428 ± 0.1783 | 0.4158 | 0.3404 | 2141.2 |
| `wiki_stance_tr` | `bert-base-turkish-cased` | `cls` | `cls` | 0.0 | `full` | 3 | 0.5651 ± 0.3153 | 0.6527 | 0.5435 | 3156.8 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `128` | 3 | 0.6597 ± 0.0115 | 0.6702 | 0.6268 | 5208.9 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `16` | 5 | 0.4656 ± 0.0592 | 0.4758 | 0.4646 | 3027.9 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `32` | 5 | 0.5958 ± 0.0655 | 0.6000 | 0.5841 | 3024.0 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `64` | 3 | 0.6229 ± 0.0129 | 0.6351 | 0.6217 | 5213.3 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `letter` | 0.0 | `full` | 3 | 0.7128 ± 0.0347 | 0.7246 | 0.6803 | 5203.1 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `128` | 3 | 0.7035 ± 0.0260 | 0.7140 | 0.7011 | 5202.3 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `16` | 5 | 0.5551 ± 0.0411 | 0.5810 | 0.5532 | 3024.5 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `32` | 5 | 0.5910 ± 0.0497 | 0.6010 | 0.5819 | 3022.8 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `64` | 3 | 0.6428 ± 0.0512 | 0.6579 | 0.6402 | 5200.3 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.0 | `full` | 3 | 0.7204 ± 0.0493 | 0.7281 | 0.7040 | 5201.9 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.2 | `32` | 3 | 0.5934 ± 0.0609 | 0.6245 | 0.5897 | 3391.9 |
| `wiki_stance_tr` | `modernbert-tr-base` | `atp` | `word_tr` | 0.2 | `full` | 3 | 0.7222 ± 0.0418 | 0.7316 | 0.7020 | 7899.4 |
| `wiki_stance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `128` | 3 | 0.6540 ± 0.0216 | 0.6737 | 0.6093 | 4499.1 |
| `wiki_stance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `16` | 5 | 0.4566 ± 0.0818 | 0.4800 | 0.4492 | 2966.3 |
| `wiki_stance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `32` | 5 | 0.5206 ± 0.1232 | 0.5568 | 0.5179 | 2964.5 |
| `wiki_stance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `64` | 3 | 0.6091 ± 0.0309 | 0.6210 | 0.5973 | 4510.1 |
| `wiki_stance_tr` | `modernbert-tr-base` | `cls` | `cls` | 0.0 | `full` | 3 | 0.7248 ± 0.0353 | 0.7316 | 0.6945 | 4515.4 |
| `wiki_stance_tr` | `modernbert-tr-base` | `prompted_cls` | `prompted_cls` | 0.0 | `32` | 3 | 0.5791 ± 0.0772 | 0.5825 | 0.5717 | 2968.3 |
| `wiki_stance_tr` | `modernbert-tr-base` | `prompted_cls` | `prompted_cls` | 0.0 | `full` | 3 | 0.7072 ± 0.0172 | 0.7281 | 0.6852 | 4502.7 |

## 4. Eşli Bootstrap Anlamlılık Testleri (n=5000)

| Veri Seti | Karşılaştırma (A vs B) | k | Δ Macro-F1 (A-B) | %95 Güven Aralığı | p-değeri |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `wiki_stance_tr` | `ATP(word_tr) vs CLS` | `32` | +0.2477 | [+0.1642, +0.3295] | 0.0000 |
| `wiki_stance_tr` | `ATP(word_tr) vs ATP(letter)` | `32` | -0.0736 | [-0.1397, -0.0071] | 0.0320 |
| `wiki_stance_tr` | `Prompted-CLS vs CLS` | `32` | +0.1555 | [+0.0613, +0.2460] | 0.0008 |
| `wiki_stance_tr` | `ATP+MLM20 vs ATP(word_tr)` | `32` | -0.0593 | [-0.1275, +0.0086] | 0.0872 |
| `wiki_stance_tr` | `ATP(word_tr) vs CLS` | `full` | -0.0227 | [-0.0903, +0.0441] | 0.5200 |
| `wiki_stance_tr` | `ATP(word_tr) vs ATP(letter)` | `full` | -0.0448 | [-0.1217, +0.0287] | 0.2488 |
| `wiki_stance_tr` | `Prompted-CLS vs CLS` | `full` | +0.0385 | [-0.0195, +0.0993] | 0.2000 |
| `wiki_stance_tr` | `ATP+MLM20 vs ATP(word_tr)` | `full` | +0.0173 | [-0.0359, +0.0705] | 0.5288 |
| `polistance_tr` | `ATP(word_tr) vs CLS` | `32` | +0.0665 | [+0.0424, +0.0912] | 0.0000 |
| `polistance_tr` | `ATP(word_tr) vs ATP(letter)` | `32` | +0.0167 | [-0.0072, +0.0408] | 0.1688 |
| `polistance_tr` | `Prompted-CLS vs CLS` | `32` | +0.0559 | [+0.0349, +0.0780] | 0.0000 |
| `polistance_tr` | `ATP+MLM20 vs ATP(word_tr)` | `32` | -0.0154 | [-0.0387, +0.0085] | 0.2048 |
| `polistance_tr` | `ATP(word_tr) vs CLS` | `full` | +0.0013 | [-0.0171, +0.0198] | 0.8748 |
| `polistance_tr` | `ATP(word_tr) vs ATP(letter)` | `full` | +0.0044 | [-0.0129, +0.0215] | 0.6180 |
| `polistance_tr` | `Prompted-CLS vs CLS` | `full` | +0.0106 | [-0.0065, +0.0281] | 0.2252 |
| `polistance_tr` | `ATP+MLM20 vs ATP(word_tr)` | `full` | +0.0060 | [-0.0097, +0.0215] | 0.4564 |
