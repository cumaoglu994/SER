# TurEV-DB eğitim başlangıcı

Komutları SER klasöründe çalıştırın. Python 3.14 ile test edildi. Bu bilgisayarda bağımlılıklar hazır. Yeni bir ortam için `python3 -m pip install -r requirements-tez.txt` kullanın.

```sh
# İlk kurulumda bir kez. Bu çalışma alanında zaten tamamlandı.
python3 veri_hazirla.py
# Temiz sesler ve özellikler hazırsa buradan başlayın.
python3 -m unittest -v test_tez
python3 egit.py --model hgb
python3 egit.py --model svm
```

Tek protokol için eğitim komutuna `--protocol record` veya `--protocol speaker` ekleyin. Komutlar CPU kullanır. Eski betikler data/processed ve data/dataset.csv üzerinde çalışır. Yeni eğitim bu iki kaynağı ve eski transkripsiyonları kullanmaz.

## Veri kaynağı ve dönüşümler

- Yalnızca data/raw/TurEV-DB/Sound Source altındaki 1.735 orijinal kayıt kullanılır. Önceki tabloda 349 ad üçer kez geçtiği için 698 fazla satır vardı. Model Output for Test Data içindeki filtrelenmiş kopyalar dışarıda tutulur.
- 44,1 kHz mono kayıtlar 16 kHz'e örneklenir. Uç sessizlikleri çerçeve RMS tepesinin 40 dB altı eşikle kesilir. Hedef RMS 0,1, tepe sınırı 0,99 olarak seçildi. PCM16 çıktı data/clean/audio altında saklanır. Bu ayarlar bildirinin birebir tekrarı olarak yorumlanmamalı.
- data/clean/manifest.csv içindeki audio yolu data/clean dizinine göredir. label sırası Happy 0, Sad 1, Calm 2, Angry 3. Dosya adındaki ilk sayı konuşmacı kimliği varsayılır. 7895_hl_ogul1.wav için word_raw aynen korunur, word_group içinde ogul ile gruplanır. Bu varsayım sesle doğrulanmadı ve mevcut modellerde sözcük kullanılmıyor.
- data/clean/opensmile.npz eski veri deposunun Extracted CSV dosyalarından gelen 1.582 özelliği içerir. Bunlar temiz seslerden yeniden çıkarılmadı. Ses modelleri ileride aynı manifest ve katlarla çalışabilir. Sesin kimliği, adı, sözcük, sınıf ve konuşmacı modele girdi olarak verilmez.
- data/clean/audit.json dosya özetlerini ve sayıları tutar. Hazırlık mevcut temiz dizinin üzerine yazmaz. Yeniden üretmek için eski dizini başka bir adla arşivleyin.

## Değerlendirme ve kullanım

record_fold sınıf oranları korunmuş 5 kat (tohum 42), speaker_fold bir konuşmacının tamamen ayrıldığı 6 kattır. 1157 yalnız iki duygu içerir. Ölçütler her kaydın bir kez dışarıda kaldığı birleştirilmiş tahminlerden hesaplanır. Eğitim sabit ayarlıdır. Gelecekte parametre araması yalnız dış eğitim katındaki iç doğrulamada yapılmalıdır.

Her runs alt dizininde metrics.json, predictions.csv ve confusion.csv bulunur. Matris satırları gerçek, sütunları tahmin edilen sınıflardır. full_model.joblib değerlendirme sonrası bütün veriyle eğitilen model ve sıralı özellik isimlerini içerir. Doğrudan WAV kabul etmez. Yalnız güvenilir yerel model dosyalarını yükleyin.

```python
from pathlib import Path
import joblib
import numpy as np
from egit import load_data

df, X, columns, _ = load_data()
path = sorted(Path("runs").glob("*-hgb-record/full_model.joblib"))[-1]
bundle = joblib.load(path)
assert np.array_equal(bundle["columns"], columns)
print(bundle["model"].predict(X[:1]))  # Yalnızca yükleme örneği
```

Üretilen sesler ve deney dizinleri yerel tutulur. Git bu dosyaları izlemez.
