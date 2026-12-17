# Veri Setleri ve Lisans Notu

Bu depoda üçüncü taraf ham veri dosyaları (`data/raw/`) ve işlenmiş metin bölmeleri (`data/processed/*/*.jsonl`) bilerek paylaşılmamaktadır. Bunun nedeni hem veri seti lisanslarına uymak hem de sosyal medya kaynaklı kullanıcı metinlerini KVKK kapsamında doğrudan açık depoya koymamaktır.

## Tek Komutla İndir ve Hazırla

```bash
python scripts/prepare_data.py
```

Bu komut iki veri setini resmi kaynaklarından indirir, temizler, eğitim ve test arasında sızıntı olup olmadığını denetler ve `data/processed/` altına yazar.

## Birincil Kaynaklar

- **Wiki-Stance-TR:** [copenlu/wiki-stance](https://huggingface.co/datasets/copenlu/wiki-stance) (Türkçe Vikipedi silme tartışmaları)
- **PoliStance-TR:** [ByUnal/polistance-tr](https://github.com/ByUnal/polistance-tr) (Türkçe siyasi duruş tespiti)

*Not: `data/processed/dataset_report.json` ve bölme manifestleri ham kullanıcı metni içermediği için depoda yer alabilir.*
