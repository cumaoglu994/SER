# Son konuşmacı bağımsız deney

Her dış turda beş eğitim konuşmacısından biri sırayla doğrulama için ayrıldı. İç doğrulamada toplam doğru sayısı en yüksek seçenek kullanıldı. Eşitlikte inner.csv sütun sırası geçerlidir. Aynı iki konuşmacıyı dışarıda bırakan eğitimler paylaşıldı. Her test kaydında yalnız o kaydın ses sürümleri kullanıldı.

| Seçenek | Sabit kullanıldığında doğru |
|---|---:|
| control · Aşama 24 ile aynı çoklu ses sürümü | 1.450 |
| intercept · Konuşmacı ve konuşmacı-sınıf etkisi | 1.018 |
| hard · Zor kayıtlara daha yüksek ağırlık | 1.433 |
| robust · Zor kayıtlara daha düşük ağırlık | 1.428 |
| metric · Sınıf merkezlerinden öğrenilen benzerlik | 1.449 |
| joint · Konuşmacı etkisi, zor kayıtlar ve merkezler | 956 |
| smooth · Daha yüksek düzenlileştirme ve merkezler ile konuşmacı etkisi | 1.238 |
| light · Azaltılmış konuşmacı etkisi ve düzenlileştirme | 1.120 |
| blend · Sekiz yöntemin ortalama puanı | 1.428 |

Zorluk, yalnız eğitim kümesi içinde ilgili konuşmacı çıkarıldığında oluşan tahmin hatasından hesaplandı. Merkez hesabında bir konuşmacıda eksik olan sınıfın katkısı sıfır alındı. Konuşmacıya özgü ek terimler yeni konuşmacı için sıfırdır.

İç seçim dört kez control, birer kez hard ve robust yöntemlerini seçti. Toplam 1.433 doğru, %82,59 doğruluk, 0,8258 makro F1 ve %82,44 ortalama sınıf duyarlılığı elde edildi. 302 hatanın 123’ü sakin ve üzgün arasındaydı. Yeni yöntemler sabit kontrolü geçemedi.

Yerel SER dizininde `.venv/bin/python stage25.py` kayıtlı özelliklerle deneyi tekrarlar. [Ölçütler](tez_asama25/metrics.json) dosyasında matris satırları gerçek, sütunlar tahmin edilen sınıftır. Sıra mutlu, üzgün, sakin, kızgındır. [İç doğrulama](tez_asama25/inner.csv) ve [tahminler](tez_asama25/predictions.csv) ayrı tutuldu.
