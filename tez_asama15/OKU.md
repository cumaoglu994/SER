# Aşama 15 · İstatistiksel değerlendirme

Bulgular.md düzenlenebilir metindir. Grafikler ayrı PDF ve 350 dpi PNG olarak grafikler dizinindedir. Tablolar UTF-8 CSV biçimindedir. accuracy, uar, macro_f1 ve değişim sütunları 0–1 ölçeğindedir. Modeller tablosundaki record_fold kayıt bazlı beş katı, speaker_fold altı konuşmacılı LOSO düzenini belirtir.

## Yeniden üretim

SER dizininde önceki deneylerin çıktıları ve veri manifesti korunmalıdır. Komut dosyaları Python ortamındaki numpy, pandas, scikit-learn, matplotlib ve PyMuPDF paketlerini kullanır.

```sh
.venv/bin/python stage15_report.py
shasum -a 256 -c tez_asama15/tablolar/kaynak_sha256.txt
```

İlk komut istatistikleri, grafikleri ve raporu yeniden üretir. Salt istatistik için stage15_stats.py yeterlidir. Metindeki sayısal yorumlar bu veri sürümü için yazılmıştır. Yeni veri veya model için metin yeniden gözden geçirilmelidir. Önceki deneylere ait kişisel ses dosyaları ve kayıt bazlı skorlar dağıtım paketinde yoktur.

## Analiz notları

- Ana karşılaştırma aşama 14 iç seçimli model ve aşama 12 Center Loss modelidir. Her iki model aynı altı konuşmacı üzerinde değerlendirilmiştir. p değeri bu iki modelin kayıt sayısıyla ağırlıklı doğruluk farkına aittir. Ayrı modellerin her biri için anlamlılık testi yapılmamıştır.
- Altı konuşmacıdan her biri için doğru sayısı farkına artı veya eksi işaret verildi. Tüm 64 olasılıkta mutlak toplam farkı en az 52 olan 10 durum vardır. Bu, işaret değiştirilebilirliği varsayımı altında iki yönlü keşifsel sınamadır. Kayıtları bağımsız sayan bir test uygulanmadı.
- Bootstrap hesabında bir kişinin tüm kayıtları birlikte yeniden örneklendi. Tek bir kombinasyonda yalnız iki sınıf içeren 1157 altı kez seçildi. Dört sınıflı makro F1 ve UAR bu kombinasyon için tanımsız kabul edildi. Bu ölçütler 46.655, doğruluk 46.656 örneklemle hesaplandı.
- ROC ve PR için iç seçimli modelin her dış katına ait dört karar skoru, kayıt sırası ve sınıf tahmini denetlenerek birleştirildi. Her sınıfın AP değeri ile basit sınıf payı roc_pr.csv içindedir. Grafiklerdeki hata matrisleri satır bazında normalize edilmiştir.
