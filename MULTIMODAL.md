# Wav2Vec 2.0, BERTurk ve openSMILE ile çapraz dikkat

## Deney düzeni

Beş kayıt katı önceki deneylerle aynıdır. Her katta 1.388 eğitim ve 347 test kaydı bulunur. Aynı kişiler iki tarafta da görülebilir. Bu katlar geliştirmede tekrar kullanıldığı için elde edilen sayılar bağımsız bir nihai test veya yeni konuşmacı başarısı olarak sunulmamalıdır.

- Wav2Vec 2.0 Base, 16 kHz temiz sesler üzerinden çalışır. İkinci ve altıncı katmanları birleştirilir, zaman ekseni 12 aralığa havuzlanır. Ayrı bir dal 2, 6, 9 ve 12. katmandan ortalama ve standart sapma içeren 6.144 özelliği kullanır.
- BERTurk sabit tutulur. Özel belirteçler ve dolgu dışındaki son katman vektörlerinin ortalaması 768 boyutlu metin girdisidir. Ön eğitimli kodlayıcıların ağırlıkları güncellenmez.
- openSMILE dalı veri deposundaki 1.582 hazır özelliği kullanır. Model girdileri duygu, kişi kimliği veya dosya adını içermez.
- Her dış katta ortalama ve standart sapmalar yalnız eğitim kayıtlarından hesaplanır. Ağ, metin sorgusuyla 12 akustik zaman adımına dört başlıklı çapraz dikkat uygular. Akustik ortalama bir artık bağlantı ile eklenir. Metin ve üç dalın temsilleri her gizli boyut için üç kapı ağırlığı belirler. Ağırlıklar softmax ile toplamı bire eşit olacak şekilde hesaplanır.
- Her model 16 dönem boyunca AdamW ile eğitilir. Başlangıç öğrenme oranı 0,002, ağırlık azaltma 0,03, etiket yumuşatma 0,04, mini grup büyüklüğü 128. Dış testte dönem seçilmez. Tohumlar 42, 43 ve 44. Üç ağın sınıf skorlarının ortalaması alınır.
- İkinci değerlendirmede önceki akustik Stacking modelinin aynı dış kat için kaydedilmiş sınıf olasılıklarının logaritmasına yeni ağın ortalama skorunun 0,75 katı eklenir. Sonuca softmax uygulanır. Bu sabit katsayı ile alınan sonuçlar tabloda ayrı gösterilir. Kullanım için tüm veriyle eğitilen dosyalar test ölçümünde kullanılmaz.

## Metin kaynakları ve sınırlar

| Kod | Kaynak |
|---|---|
| asr | data/dataset.csv dosyasındaki eski Whisper dökümleri. Aynı dosya adı için birden çok farklı metin bulunmadığı denetlenir. Yeni temiz seslerden yeniden üretilmedi. |
| reference | Dosya adındaki sözcük bölümünden oluşturulmuş 82 sözcüklük Türkçe eşleme. Örneğin koy için köy ve satir için satır varsayıldı. Eşlemeler dinlenerek doğrulanmadı. Bu deneyde hedef sözcük önceden biliniyor. |
| no_text | Metin girdisi sıfır. Aynı ağ eğitilir, çapraz dikkat sabit öğrenilebilir sorguya dönüşür. |

Kayıt bazındaki eşlemeler data/clean/mm_texts.csv dosyasındadır. Tekrarlanan kısa sözcükler, metnin ayırt ediciliğini sınırlar. Otomatik dökümlerdeki hatalar veya noktalama da ses özelliklerini dolaylı yansıtabilir.

## Çalıştırma

SER dizininde requirements-wav.txt ortamı, yerel ön eğitimli model önbelleği, önceki wav_base.npz ve 20261222-182848-wav-stack dizini kullanılır. İlk komut metin ve ses önbelleğini yeniden üretir. İkinci komut yeni bir eğitim dizini açar. Üçüncü komutta bu yeni dizini kullanın.

```sh
python3 mm_features.py
python3 multimodal.py
python3 mm_evaluate.py runs/20261222-184401-mm
sh stack_python.sh -m unittest -v test_mm
```

Birleşik tahmin için hem ilgili .pt dosyası hem de önceki Stacking full_model.joblib gereklidir. Aşağıdaki örnek stack_python.sh ortamında hazır özellikleri kullanır. Bu işlem yeni bir başarı ölçümü değildir.

```python
from multimodal import load_inputs
from mm_predict import Predictor
df, data, columns, audit = load_inputs()
m = Predictor("runs/20261222-184401-mm/asr.pt", with_stack=True)
print(dict(zip(m.labels, m.predict({k:v[:1] for k,v in data.items()})[0])))
```

## Uyarlamalı birleştirme

Ek deneyde önceki aşamanın 10 akustik sınıflandırıcısının skorlarına otomatik dökümlü CrossGate ağının dört skoru eklendi. Her dış eğitim kümesinde üç iç kat kullanıldı. Ağın iç tahminleri 42 tohumu ile, dış tahminleri üç tohumun ortalama skoruyla oluşturuldu. Üst katman, her uzmanın ilk iki sınıf skoru arasındaki farklara göre kayıt başına 11 ağırlık öğrenir. Bu deneyde üst katman yalnız dış eğitim bölümünden üretilen kat dışı skorları gördü.

```sh
python3 mm_adaptive.py runs/20261222-184401-mm
sh stack_python.sh -m unittest -v test_tez test_hgb test_stack test_wav test_mm
```

Uyarlamalı çıkarımda asr.pt ile aynı dizindeki adaptive.pt gerekir. Predictor nesnesinin predict çağrısında adaptive=True kullanılır. Ana model dosyaları kodlayıcıları içermez ve önceden çıkarılmış özellikler bekler.

## Sonuçlar

Deney dizini runs/20261222-184401-mm. Doğruluk ve Macro F1 tüm dış katlardaki 1.735 tahmin birleştirilerek hesaplandı.

| Yöntem | Doğru | Doğruluk | Macro F1 |
|---|---:|---:|---:|
| Önceki akustik Stacking | 1.639 | %94,47 | 0,9442 |
| CrossGate, metinsiz | 1.584 | %91,30 | 0,9118 |
| CrossGate, eşlenmiş sözcük | 1.573 | %90,66 | 0,9055 |
| CrossGate, Whisper | 1.581 | %91,12 | 0,9098 |
| Stacking + metinsiz ağ | 1.631 | %94,01 | 0,9395 |
| Stacking + eşlenmiş sözcük | 1.631 | %94,01 | 0,9395 |
| Stacking + Whisper | 1.633 | %94,12 | 0,9405 |
| Uyarlamalı birleştirme + Whisper | 1.629 | %93,89 | 0,9385 |

Sabit birleşimde otomatik dökümler metinsiz sürüme kıyasla iki ek doğru sağladı. Tek başına ağda ise üç doğru kaybedildi. Bu veri setinde metin kolu tutarlı bir artış göstermedi. En iyi çok modlu sürüm önceki akustik Stacking modelinin 18 hatasını düzeltirken 24 yeni hata yaptı. 102 hatanın 64'ü sakin ve üzgün sınıfları arasındadır. %95'i aşmak için 1.649 doğru gerekir. En iyi çok modlu sürümde 16, akustik modelde 10 ek doğruya ihtiyaç var. Bu sonuçlar yeni konuşmacılar veya serbest konuşma için genellenmemelidir.
