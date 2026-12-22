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

## HistGradientBoosting optimizasyonu

```sh
python3 hgb_optimize.py
python3 -m unittest -v test_tez test_hgb
```

Bu deney kayıt bazlı beş dış katı korur. Her dış eğitim kümesi kendi içinde üçe bölünür. Başlangıç modeli ve altı yeni ayar ailesinin 60, 110 ve 160 yinelemedeki tahminleri toplam 19 aday oluşturur. Aynı eğitim sırasında ara tahminler alınır. İç doğrulamada doğru tahmin sayısı en yüksek aday seçilir. Eşitlikte düşük aday numarası, ardından az yineleme tercih edilir. ANOVA F puanına göre 320 veya 640 veya 800 özellik seçimi yalnız ilgili eğitim bölümünde yapılır. Tüm özellikleri kullanan adaylar da yarışır.

Adayların parametre sırası GRID içinde özellik sayısı, en fazla yaprak, öğrenme oranı, L2 katsayısı, her bölmede değerlendirilen özellik oranı, yaprak başına en az örnek ve kutu sayısıdır. Dış testte single sütunu tohum 42 ile seçilen tek modeli, prediction sütunu aynı ayardaki 42–48 tohumlarının olasılık ortalamasını gösterir. Başlangıç modeli seçilirse tek model kullanılır. Dış test verilerine göre parametre seçilmez.

runs altındaki hgb-opt-record dizininde inner_1.csv ile inner_5.csv arasındaki dosyalar seçim puanlarını tutar. inner_full.csv tüm kayıtlarla üretilecek modelin ayar seçimi içindir. Bu puanlar test sonucu değildir. metrics.json içindeki folds ve full alanları sırasıyla aday numarası ve yineleme sayısı çiftlerini içerir. Tam veriyle eğitilmiş model değerlendirme dışında tutulur. test_hgb son tamamlanmış deneyde seçimlerin, tahminlerin ve kayıtlı modelin tutarlılığını sınar.

## Dört modelle Stacking

Python 3.14 ortamında SER dizininden çalışın. Mevcut .venv bu bilgisayardaki kurulu bilimsel paketleri kullanıyor. Yeni kurulumda `python3 -m venv .venv` ve `.venv/bin/python -m pip install -r requirements-stack.txt` yeterlidir. macOS başlatıcısı sklearn paketinde mevcutsa libomp.dylib yolunu yalnızca ilgili süreç için tanımlar.

```sh
sh stack_python.sh stacking.py
# Aşağıdaki dizini eğitim çıktısında yazdırılan dizinle değiştirin.
sh stack_python.sh stack_log.py runs/20261222-181939-stack-record
sh stack_python.sh -m unittest -v test_tez test_hgb test_stack
```

Stacking, TurEV-DB hazır özniteliklerini kullanır. Beş dış katın her birinde 1.388 eğitim örneği üç iç kata ayrılır. Taban modeller bir iç katı dışarıda bırakarak o kat için dört sınıf olasılığı üretir. Böylece her kayıt için toplam 16 sütun elde edilir. İlk lojistik regresyon ham olasılıkları kullanır. İkinci sürüm olasılıkları en az 1e-7 ile sınırlayıp logaritmasını alır, iç tahminlerde standartlaştırır ve ayrı bir lojistik regresyon eğitir. İki yöntemde de dış test için taban modeller dış eğitim kümesinin tamamında yeniden eğitilir.

Her inner dosyasında ids manifestteki sıfır tabanlı satır numaralarıdır. fold iç doğrulama katıdır. outer dosyaları dış test olasılıklarını içerir. Sınıf sırası Happy, Sad, Calm, Angry şeklindedir. config.json model ayarlarını içerir. full_model.joblib dört taban modeli ve ham olasılıkları kullanan üst modeli saklar. log_meta.joblib aynı tabanlarla kullanılacak ikinci üst modeldir. Bu dosyalar bütün veride üretildiğinden kayıtlı modellerin eğitim kümesi tahminlerini performans ölçümü için kullanmayın.

Yerel modelleri yükleme örneği (stack_python.sh üzerinden çalıştırın)

```python
from pathlib import Path
import joblib
import numpy as np
from egit import load_data
from stack_models import predict

folder = Path("runs/20261222-181939-stack-record")
bundle = joblib.load(folder / "full_model.joblib")
df, X, columns, _ = load_data()
np.testing.assert_array_equal(columns, bundle["columns"])
meta = bundle["meta"]  # Alternatif olarak joblib.load(folder / "log_meta.joblib")
p = predict(bundle["base"], meta, X[:1])["stacking"][0]
print(dict(zip(bundle["labels"], p)))
```
