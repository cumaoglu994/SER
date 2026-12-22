# Aşama 13 · ITUDB ile ek eğitimin değerlendirilmesi

ITUDB seslerine henüz erişilemedi. Birleşik eğitim sonucu yok. Kontrol koşulunda TurEV-DB ile yeniden eğitilen Emotion2Vec+ Base ve Large, HuBERT ve Center Loss modeli 1.735 kayıtta 1.346 doğru tahmin (%77,58) ve 0,7734 makro F1 verdi. %80'i aşmak için en az 1.389 doğru tahmin gerekiyor.

[İTÜ yayın kaydı](https://research.itu.edu.tr/tr/publications/i%C5%9Fitsel-i%C5%9Faretler-kullanilarak-duygu-tanima/) ve [veri setinin tanımı](https://dergipark.org.tr/en/download/article-file/4236613#page=8) esas alındı. İkinci yayın 28 konuşmacı ve 588 kayıt bildiriyor. Üç ortak duygu için teorik üst sınır 252 kayıt (28 × 3 × 3). Eldeki arşiv kontrol edilmeden bu sayı eğitim örneği sayısı olarak kullanılmamalı. [İTÜ iletişim sayfası](https://research.itu.edu.tr/tr/persons/g%C3%B6khan-ince/) ve [talep metni](ITUDB_ERISIM.md).

| ITUDB | TurEV-DB | Kullanım |
|---|---|---|
| Mutluluk | Happy | Ek eğitim |
| Üzüntü | Sad | Ek eğitim |
| Öfke | Angry | Ek eğitim |
| Olağan, bıkkınlık, korku, tiksinme | — | Hariç |
| — | Calm | Yalnız TurEV-DB |

Olağan ile sakin eşdeğer kabul edilmedi. Her dış katta bir TurEV-DB konuşmacısı ayrılır. Diğer beş konuşmacıya ortak sınıflardaki ITUDB kayıtları eklenir. Normalizasyon yalnız eğitimden hesaplanır. Testte her kayıt kendi sesinden tahmin edilir. Aşama 12'nin iç LOSO ile seçtiği Center Loss ayarları kat bazında sabittir. Üç tohumun olasılıkları ortalanır. Tüm verilerle eğitilen center_full.pt puanlamaya girmez. Önceki aşamalarda aynı dış katlar incelendiğinden karşılaştırma keşifseldir.

## Tekrar çalıştırma

SER dizininde çalıştırın. Önceki aşamaların yerel özellikleri, kodlayıcıları ve runs/20261222-stage12 çıktıları gereklidir.

```sh
.venv/bin/python test_stage13.py
.venv/bin/python stage13.py --control
```

Teknik test TurEV-DB'nin altıncı konuşmacısından üç kaydı geçici ek veri olarak kullanır. Bu işlem ITUDB başarısını ölçmez.

Arşiv edinildiğinde gerçek etiket tablosundan data/raw/ITUDB/manifest.csv oluşturulur. UTF-8 CSV sütunları audio (CSV'ye göre göreli ses yolu), speaker (anonim konuşmacı kodu), emotion (duygu adı) olmalıdır. Dosya adlarından otomatik etiket tahmini yapılmaz. Konuşmacıların iki derlem arasında farklı olduğu veri sağlayıcısından teyit edilmelidir. Ayrı grup kodları ve ses özetleri aynı kişinin farklı kayıtlarını saptayamaz.

```sh
.venv/bin/python stage13.py --itudb data/raw/ITUDB/manifest.csv
```

Yeni runs dizinindeki itudb_audit.csv eşleşen ve dışarıda kalan kayıtları gösterir. predictions.csv tek kayıt tahminlerini, metrics.json ise başarıyı ve önceki modele göre düzeltilen veya bozulan tahmin sayılarını içerir. [Kontrol sonuçları](runs/20261222-200843-stage13-control/metrics.json).
