# Wav2Vec 2.0 ve openSMILE ile Türkçe duygu sınıflandırma

TurEV-DB üzerinde kayıt bazlı beş katlı değerlendirmede birleşik Stacking modeli 1.735 kayıttan 1.639’unu doğru sınıflandırdı. Doğruluk %94,47 ve Macro F1 0,9442 oldu. Aynı katlardaki önceki logaritmik Stacking modeline göre 76 hata düzeldi ve 26 yeni hata oluştu. Net fark 50 kayıt veya 2,88 yüzde puandır.

| Yöntem | Kayıt doğruluğu | Macro F1 | Konuşmacı bağımsız doğruluk | Macro F1 |
|---|---:|---:|---:|---:|
| openSMILE, çekirdek ridge | %87,78 | 0,8753 | %46,28 | 0,4529 |
| Wav2Vec 2.0, çekirdek ridge | %85,65 | 0,8518 | %54,35 | 0,5231 |
| İç katlarda ağırlık seçilen erken füzyon | %90,66 | 0,9053 | %54,06 | 0,5341 |
| Önceki logaritmik Stacking | %91,59 | 0,9142 | Ölçülmedi | Ölçülmedi |
| Wav2Vec 2.0 + openSMILE Stacking | **%94,47** | **0,9442** | Ölçülmedi | Ölçülmedi |

## Yöntem ve sınırlamalar

- Temizlenmiş 16 kHz sesler kayıt başına standartlaştırıldı. Sabit Wav2Vec 2.0 kodlayıcısının 2, 6, 9 ve 12. katmanlarında zaman boyunca ortalama ve standart sapma hesaplandı. Aynı uzunluktaki kayıtlar birlikte işlendi. Her kayıtta 6.144 ses özelliği elde edildi. Depodaki 1.582 openSMILE özelliği orijinal veri setinden geldi.
- Temel ve SUPERB kontrol noktaları bu katmanlarda birebir aynı sayısal temsilleri verdi. SUPERB sınıflandırma başlığı kullanılmadı. Bu nedenle erken füzyon taramasındaki iki Wav2Vec ağırlığı fiilen toplanır. Son Stacking modelinde yalnız temel kodlayıcı kullanıldı.
- Erken füzyonda ölçekleyiciler yalnız ilgili eğitim kısmına uyarlandı. Bloklar birim uzunluğa getirildi. RBF çekirdekli ridge için ağırlık ve düzenleme seçimi iç katlarda yapıldı. Konuşmacı deneyinde iç ve dış ayrımlar dosya adından çıkarılan konuşmacı kimliğine göre yapıldı.
- Son deneyde önceki CatBoost, XGBoost, LightGBM ve HGB modellerinin kaydedilmiş kat dışı olasılıkları kullanıldı. Dört tek katman modeli, dört katmanın birleşimi ve openSMILE ile eşit ağırlıklı birleşim için altı ridge sınıflandırıcısı eğitildi. Her modelin dört sınıf skoru ve ağaçların 16 log olasılığı toplam 40 girdi oluşturdu. Standartlaştırma ve lojistik regresyon üç iç katın tahminlerinden öğrenildi. Beş dış katın her birinde 347 kayıt ayrıldı.
- Bu geliştirme deneyinde dış katlar önceki aşamalarda da kullanıldı. Aynı kişilerin başka kayıtları eğitimde bulunabilir. Yeni konuşmacı sonuçları yalnızca ilk üç satıra aittir. Bağımsız nihai test ve yeni konuşmacılarda birleşik Stacking değerlendirmesi ayrıca yapılmalıdır.

## Dış test sonuçları

| Kat | Doğru / 347 | Doğruluk |
|---|---:|---:|
| 1 | 323 | %93,08 |
| 2 | 333 | %95,97 |
| 3 | 319 | %91,93 |
| 4 | 332 | %95,68 |
| 5 | 332 | %95,68 |

Satırlar gerçek sınıfı, sütunlar tahmini gösterir. 96 hatanın 59’u sakin ve üzgün arasındadır.

| Sınıf | Mutlu | Üzgün | Sakin | Kızgın |
|---|---:|---:|---:|---:|
| Mutlu | 339 | 3 | 7 | 8 |
| Üzgün | 1 | 449 | 32 | 1 |
| Sakin | 4 | 27 | 373 | 4 |
| Kızgın | 5 | 1 | 3 | 478 |

## Yeniden çalıştırma

SER dizininde mevcut Python ortamı ve yerel Hugging Face önbelleği kullanılır. Sürümler requirements-wav.txt ve wav_features.py içinde kayıtlıdır. Özellik çıkarımı yerel önbellekteki iki sabit sürümü gerektirir. İlk komut mevcut WAV özellik dosyalarını yeniden üretir. Önceki Stacking deneyi korunduğu sürece ağaçları yeniden eğitmek gerekmez.

```sh
python3 wav_features.py
python3 wav_fusion.py
sh stack_python.sh wav_stack.py runs/20261222-181939-stack-record
sh stack_python.sh -m unittest -v test_tez test_hgb test_stack test_wav
```

Sonuç dizinleri runs/20261222-182744-wav-record, runs/20261222-182756-wav-speaker ve runs/20261222-182848-wav-stack. Son dizindeki full_model.joblib tüm kayıtlar üzerinde eğitilmiş kullanım modelidir. Wav2Vec kodlayıcısı dosyaya dahil değildir. Aşağıdaki örnek önceden çıkarılmış özelliklerle çalışır ve performans ölçmez.

```python
import joblib
from wav_stack import predict
from wav_fusion import inputs
df, blocks, columns, audit, sources = inputs()
bundle = joblib.load("runs/20261222-182848-wav-stack/full_model.joblib")
p = predict(bundle, blocks[0][:1], blocks[1][:1])[0]
print(dict(zip(bundle["labels"], p)))
```
