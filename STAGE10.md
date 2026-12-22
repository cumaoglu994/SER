# Emotion2Vec+ Large ve HuBERT ile tek kayıt LOSO

## Deney protokolü

TurEV-DB üzerinde altı dış katın her birinde bir konuşmacının bütün kayıtları dışarıda bırakıldı. Kalan beş kişinin kayıtları ölçekleme ve eğitim için kullanıldı. Test kişisinden kalibrasyon örneği alınmadı. Testte her kaydın tahmini tek başına üretilebilir. Her kayıt toplam puana bir kez katıldı. Geliştirme boyunca aynı katların tekrar kullanılması ve ön eğitim verilerinin TurEV-DB ile örtüşme durumunun bilinmemesi sonuçların yorumunu sınırlar.

### Model

- [Emotion2Vec+ Large](https://huggingface.co/emotion2vec/emotion2vec_plus_large) için [ONNX sürümünün](https://huggingface.co/Voldorn/emotion2vec-plus-large-onnx) son zaman ortalamasından önceki 1.024 boyutlu çerçeve dizisi alındı. Dokuz sınıflı hazır tahminler kullanılmadı. Her ses sekiz sıralı bölgeye ayrıldı. Bölge ortalamaları ve ikinci momentleri kullanılarak öğrenilebilir dikkat ağırlıklarıyla ağırlıklı ortalama ve standart sapma hesaplandı.
- HuBERT Base LS960 için önceki aşamada çıkarılan 2, 4, 6, 9 ve 12. katmanların istatistikleri arasında ikinci bir dikkat katmanı ağırlık öğrendi. Her iki kodlayıcı sabit kaldı. İki temsil 128 boyuta indirildi. HuBERT katkısını sigmoid kapısı belirledi.
- Dört sınıflı çapraz entropiye 0,15 katsayısıyla denetimli karşıt kayıp eklendi. Aynı duygu etiketindeki farklı kayıtlar pozitif çiftlerdir. Bir kayıt kendisiyle eşleştirilmedi. Karşıt öğrenme için 32 boyutlu izdüşüm ve 0,12 sıcaklık kullanıldı.
- AdamW, başlangıç öğrenme oranı 0,0015, kosinüs çizelgesi, 16 dönem, 128 kayıtlık gruplar. 42, 43 ve 44 tohumlarının sınıf olasılıkları ortalandı. Test puanına göre dönem seçilmedi.
- no_contrast kolu yalnız çapraz entropi, no_attention kolu eşit havuzlama, large_only kolu yalnız Large özelliklerini kullandı. İlk deneyden sonra eklenen keşif amaçlı hybrid sürümünde önceki Base temsiline 0,25 × Large ve 0,10 × HuBERT dalı eklendi. Karşıt kayıp yalnız farklı kişilerin kayıtlarını karşılaştırdı ve sıcaklığı 0,15 kullandı. Birden fazla bileşen değiştiği için bu sürüm tek başına bir bileşenin etkisini ölçmez.

## Tekrarlama

SER dizininde requirements-stage10.txt paketleri ve önceki aşamalardaki yerel model önbellekleri kullanılır. large_features.py içindeki REPO ve REV ile sabitlenmiş emotion2vec_plus_large.onnx dosyası yerel Hugging Face önbelleğinde bulunmalıdır. İlk komut önbellekteki zaman dizilerini yeniden oluşturur. İkinci komuttan sonra run değişkenine o eğitimin çıktı dizinini yazın.

```sh
.venv/bin/python large_features.py
python3 stage10.py
run=runs/20261222-195103-stage10
python3 stage10_hybrid.py "$run"
python3 stage10_report.py "$run"
.venv/bin/python -m unittest -v test_stage10
.venv/bin/python stage10_predict.py "$run/fusion_full.pt" kayit.wav
```

Tahmin betiği benzer ön işlemeden geçmiş tek bir 16 kHz mono kaydı kabul eder. fusion_full.pt ve hybrid_full.pt tüm veride yeniden eğitilmiş başlıklardır. Dondurulmuş kodlayıcılar ayrıca gereklidir. Dış kat tahminleri bu kullanım modellerinden üretilmedi. speakers.csv içindeki model sütunları doğru tahmin sayılarını içerir.

## Sonuçlar

| Yöntem | Doğru / 1.735 | Doğruluk | Macro F1 |
|---|---:|---:|---:|
| Önceki Base kontrolü | 1.312 | %75,62 | 0,7514 |
| Önceki Base + DANN | 1.308 | %75,39 | 0,7490 |
| Large ve HuBERT, dikkat ve karşıt öğrenme | 1.091 | %62,88 | 0,6191 |
| Karşıt kayıp çıkarılınca | 1.088 | %62,71 | 0,6140 |
| Dikkat yerine eşit ağırlık | 1.092 | %62,94 | 0,6193 |
| Yalnız Large, dikkat ve karşıt öğrenme | 1.167 | %67,26 | 0,6694 |
| Base, Large ve HuBERT, konuşmacılar arası karşıt öğrenme | 1.345 | %77,52 | 0,7724 |

İlk birleşimde HuBERT eklemek, Large tek başına kullanıldığında elde edilen doğru sayısını 76 azalttı. Karşıt kayıp üç ek doğru sağladı. Dikkatli havuzlama, eşit ağırlığa göre bir doğru daha az verdi. Bu küçük farklardan istatistiksel üstünlük çıkarılamaz.

Ek hibrit sürüm önceki en iyi kontrolün 33 kayıt üzerine çıktı. Kazanç altı konuşmacının dördünde görüldü. 1358 ve 6783 için sırasıyla üç ve beş doğru kaybı oldu. %80'i geçmek için gereken en az 1.389 doğruya 44 kayıt kaldı. En düşük duyarlılık sakin sınıfında görüldü (253/408). Sakin–üzgün arasında toplam 135 hata vardı.

| Konuşmacı | N | Large + HuBERT doğru | Hibrit doğru |
|---|---:|---:|---:|
| 1157 | 150 | 139 | 144 |
| 1234 | 328 | 216 | 234 |
| 1358 | 328 | 207 | 246 |
| 1984 | 328 | 199 | 255 |
| 6783 | 328 | 186 | 268 |
| 7895 | 273 | 144 | 198 |

1157 yalnızca iki sınıf içerdiği için yüksek sonucu diğer kişilerle karşılaştırırken sınıf kapsamı dikkate alınmalıdır. Beş testte kayıp ve dikkat gradyanları, kat ayrımları, modelden tahminlerin yeniden üretilmesi, ölçütler ve tek kayıt çıkarımı sınandı. Ayrıca hibrit üçüncü dış kat için bir WAV kaydı yeniden kodlanarak sınıf olasılıklarının kayıtlı tahminle eşleştiği doğrulandı.
