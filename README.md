# DuyguLab · Türkçe konuşmada duygu tanıma

Proje Aşama 26 ile tamamlandı. [Word tezi](tez_asama26/Mustafa_Kashkush_Yuksek_Lisans_Tezi.docx) ve [PDF tezi](tez_asama26/Mustafa_Kashkush_Yuksek_Lisans_Tezi.pdf) danışman incelemesine hazır. [Teslim kontrol listesi](tez_asama26/Teslim_Kontrol.md) yazar ve enstitünün tamamlayacağı alanları gösterir.

## Sonuç

TurEV-DB’de mutlu, üzgün, sakin ve kızgın sınıfları için 1.735 benzersiz ses kaydı kullanıldı. Altı konuşmacının her biri bir kez test için ayrıldı. Doğruluk tüm dış tahminlerin toplamından hesaplandı. Konuşmacılar eşit sayıda kayıt içermiyor. Bir konuşmacıda yalnızca iki sınıf var.

| Deney | Doğru | Doğruluk |
|---|---:|---:|
| Tezdeki iki kodlayıcılı ses modeli | 1.398 | %80,58 |
| Aşama 22 · Beş kodlayıcı ve koşullu uzman | 1.443 | **%83,17** |
| Aşama 23 · Derin modeller | 1.438 | %82,88 |
| Aşama 24 · Çoklu çekirdek ve uzmanlar | 1.434 | %82,65 |
| Aşama 25 · Konuşmacı etkileri ve örnek ağırlıkları | 1.433 | %82,59 |

İç doğrulamalı deneylerde en yüksek doğruluk Aşama 22’de görüldü. %85’i aşmak için en az 1.475 doğru gerekiyordu. Aradaki fark 32 kayıt. Aşama 24’ün sabit ayarı 1.450 doğruya (%83,57) ulaştı. Dış sonuçlar görüldükten sonra öne çıkan bu ayar keşifsel olarak raporlandı. Tüm aşamalarda aynı konuşmacılar kullanıldığından bağımsız bir yeni test grubunda doğrulama yapılmış sayılmaz. Tezin Ek-4 bölümü bu karşılaştırmaları içerir.

## Uygulama

Yerel SER klasöründeki **DuyguLab.command** dosyasını çift tıklayın. [Kullanım kılavuzu](STAGE17.md) mikrofon, örnekler ve kapatma adımlarını açıklar. Canlı uygulama tüm kayıtlarla eğitilmiş iki kodlayıcılı modeli kullanır. Yukarıdaki oranlar tek sözcüklük kayıtlar üzerinde ölçüldü. Canlı mikrofon performansı ortama bağlıdır.

## Doğrulama

Proje veya açılmış teslim arşivinin kökünde `python3 verify26.py` komutu kayıtların eşleşmesini, doğru sayılarını, son deneyin seçimlerini ve karışıklık matrislerini kontrol eder. Eğitim çalıştırmaz.

[Son deneyin yöntemi](STAGE25.md) ve [konuşmacı sonuçları](tez_asama25/speakers.csv) incelemeye açıktır. Teslim arşivi tez, deney çıktıları ve seçili kaynak kodları içerir. Sesler, özellik önbellekleri, model ağırlıkları ve Python ortamı arşive dahil edilmedi. Deneyleri yeniden çalıştırmak ve canlı uygulamayı açmak için mevcut yerel SER ortamı gerekir.
