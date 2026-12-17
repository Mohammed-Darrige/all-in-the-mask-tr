# Sertleştirilmiş Deney Planı: Türkçe Duruş Tespiti (*"It's All in The [MASK]"* — ATP vs. Adil Rakipler)

## 1. Çalışmanın Özeti ve Dürüst Kapsam
Bu proje, Clavié ve ark. (2025) tarafından yayımlanan *"It's All in The [MASK]: Simple Instruction-Tuning Enables BERT-like Masked Language Models As Generative Classifiers"* (`arXiv:2502.03793`) çalışmasının **Answer Token Prediction (ATP)** mekanizmasını **Türkçe Duruş Tespiti (Stance Detection — 3 sınıf)** üzerinde sıfır-hile (*zero-strawman*) protokolüyle sınar.

- **Klasik `[CLS]` ince ayarı:** Encoder çıktısının `[CLS]` vektörüne sıfırdan bir lineer kafa eklenir. Adil kıyaslama için rastgele kafanın az veride aç kalmaması (*step starvation*) amacıyla minimum gradyan adımı (`>= 120` adım) ve val/CV üzerinden LR seçimi uygulanır.
- **`[MASK]` / ATP ince ayarı:** Yeni kafa eklenmez. Girdi boşluk doldurma (*cloze*) şablonuna konur (`... Duruş: [MASK]`) ve ön-eğitimli MLM başlığıyla tüm sözlüğe karşı Cross-Entropy ile tek tokenlık etiket tahmin edilir. Ayrıca makalenin asıl keşfi olan **%80 ATP + %20 rastgele MLM regülarizasyonu** (`arXiv:2502.03793`) ve **Contextual Prior Calibration** (`logit - prior_logit`) ablasyonları da test edilir.

---

## 2. Veri Setlerinin Dürüst Rolü ve Temizliği
1. **Birincil Bilimsel Görev — `wiki_stance_tr` (`copenlu/wiki-stance` Türkçe):**
   - Doğal Türkçe Vikipedi silme tartışmaları (~45 kelime ort.), açık `topic` (hedef konu) sütunu içerir ve test setinin ~%71'i eğitimde hiç görülmemiş konulardan (*unseen topics*) oluşur.
   - **Temizlik:** Vikipedi kullanıcı imzaları (`--Kullanıcı:...`, `--User:...`) ve `<4` kelimelik çöp satırlar (`Bkz:` vb.) temizlenir; nadir `merge` sınıfı çıkarılır (`delete`, `keep`, `comment`).
   - **Doğrulama Protokolü:** 44 satırlık orijinal `val` tek başına yüksek varyanslı olduğu için, hiperparametre/LR seçimi `train + val` üzerinde **`topic` gruplu 5-Katlı `StratifiedGroupKFold`** ile yapılır; `test` seti kesinlikle dokunulmaz kalır.
2. **İkincil Ölçek & Güç Görevi — `polistance_tr` (`ByUnal/polistance-tr`):**
   - 6.056 eğitim / 674 doğrulama / 1.189 test örneği ile dar %95 Wilson güven aralığı (±%2,5) sağlar.
   - **Açık Sınırlılık:** Ham veri yazarları tarafından noktalama, büyük harf ve `@mention` (hedef) bilgisi silinmiştir; bu nedenle görev raporda açıkça **"hedefsiz siyasi duruş/ton sınıflandırması"** olarak konumlandırılır.

---

## 3. Adil Klasik ve Modern Rakipler (Sıfır Strawman)
1. **Ayarlı TF-IDF (`LogisticRegression` & `LinearSVC`):** Kelime (1–2) + karakter (3–5) n-gram, `C ∈ {0.1, 0.5, 1.0, 3.0, 10.0}` doğrulama/CV üzerinden seçilir. (`Kill-Gate`: Test Macro-F1 `> 0.85` ise görev fazla kolaydır.)
2. **Donmuş Encoder Embedding + Ayarlı L2 `LogisticRegression`:** `ModernBERT-TR` ve `BERTurk` ortalama havuzlama (*mean-pool*) vektörleri üzerinde `C ∈ {0.01, 0.1, 1.0, 3.0, 10.0}` seçimi. Az veride tam ince ayar olmadan klasik lineer sondanın (*linear probe*) gücünü ölçer.
3. **Adil `[CLS]` İnce Ayarı (`ModernBERT-TR`, `TabiBERT`, `BERTurk`):**
   - `arXiv:2502.03793` ile uyumlu LR taraması (`{3e-5, 5e-5, 8e-5}`),
   - `k <= 32` için `batch_size=4, grad_accum=1` ve `>= 120` optimizer adımı tabanı,
   - **`prompted_cls` Girdi Eşitleme Kontrolü:** `[CLS]` modeline ATP ile aynı Türkçe talimat öneki verilerek farkın prompt metninden mi yoksa MLM başlığından mı geldiği ayrıştırılır.
4. **`[MASK]` ATP (`ModernBERT-TR`, `TabiBERT`, `BERTurk`):**
   - LR taraması (`{2e-5, 3e-5, 5e-5}`),
   - Harf (`A/B/C`) vs. Türkçe kelime (`sil/kal/yorum` veya `destek/karşı/nötr`) verbalizer kıyası,
   - Epoch-0 *zero-shot* ham + *prior-calibrated* skorlar,
   - **%80 ATP + %20 MLM** yardımcı kayıp ablasyonu (`mlm_aux_weight=0.2`).

---

## 4. İstatistiksel Güvence ve Pre-Registration
- **Seed Sayısı:** `k ∈ {16, 32}` için **5 seed (`42..46`)**, daha büyük `k` ve `full` için **3 seed (`42..44`)**.
- **Anlamlılık Testi:** Kaydedilen test tahminleri üzerinden **eşli bootstrap testi (`n=5000`)** ve %95 Wilson güven aralığı.
- **Negatif Sonuç Dürüstlüğü:** Adil LR, minimum adım tabanı ve donmuş embedding rakibinden sonra `[CLS]` veya donmuş probe `[MASK]`'ı geçerse ya da berabere kalırsa, bu sonuç hiçbir ayar kaydırması yapılmadan açıkça raporlanır.
