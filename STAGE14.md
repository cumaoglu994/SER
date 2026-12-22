# Aşama 14 · Tek kayıtla konuşmacı bağımsız duygu tanıma

TurEV-DB'de altı konuşmacı sırayla dışarıda bırakıldı. İç doğrulamada hem ses hazırlama biçimi hem kodlayıcıların ağırlığı seçildiğinde **1.398/1.735 doğru, %80,58 doğruluk, 0,8040 makro F1 ve %80,38 UAR** elde edildi. Konuşmacı başına eşit ağırlıklı ortalama %81,31. Ana ölçütte her kaydın ağırlığı eşittir.

| Deney | Doğru | Doğruluk |
|---|---:|---:|
| Önceki Center Loss hibriti | 1.346 | %77,58 |
| Yalnız temiz ses, ağırlık iç LOSO ile | 1.334 | %76,89 |
| Yalnız kırpılmamış ses, ağırlık iç LOSO ile | 1.380 | %79,54 |
| Temiz ve sessizlik eklenmiş, ağırlık iç LOSO ile | 1.391 | %80,17 |
| Temiz ve kırpılmamış, ağırlık iç LOSO ile | 1.396 | %80,46 |
| Üç sürüm, ağırlık iç LOSO ile | 1.397 | %80,52 |
| Sessizlik eklenmiş ve kırpılmamış, ağırlık iç LOSO ile | 1.399 | %80,63 |
| **Ses sürümleri ve ağırlık birlikte iç LOSO ile** | **1.398** | **%80,58** |
| Dış sonuçlarda en yüksek sabit ayar, iki sürüm ve eşit ağırlık | 1.404 | %80,92 |

Ses sürümleri yalnız Emotion2Vec+ Base koluna uygulanır. HuBERT daima temiz sesi kullanır. İki aşamada da test kaydının başka bir kayıtla eşlenmesi veya konuşmacı kalibrasyonu gerekmez. ITUDB kullanılmadı.

## Ana değerlendirme

| Konuşmacı | Önceki doğru | Yeni doğru | N | Doğruluk |
|---|---:|---:|---:|---:|
| 1157 | 143 | 136 | 150 | %90,67 |
| 1234 | 231 | 257 | 328 | %78,35 |
| 1358 | 250 | 267 | 328 | %81,40 |
| 1984 | 256 | 262 | 328 | %79,88 |
| 6783 | 268 | 274 | 328 | %83,54 |
| 7895 | 198 | 202 | 273 | %73,99 |

Önceki modelin 153 hatası düzelirken 101 yeni hata oluştu. Net kazanç 52 kayıt ve 3,00 yüzde puandır. Altı kişiden beşinde iyileşme görüldü. 1157 yalnızca üzgün ve kızgın sınıflarını içerir. Sakin ve üzgün arasındaki karşılıklı hata sayısı 138'den 121'e düştü.

| Gerçek / tahmin | Mutlu | Üzgün | Sakin | Kızgın |
|---|---:|---:|---:|---:|
| Mutlu | 300 | 7 | 23 | 27 |
| Üzgün | 8 | 399 | 64 | 12 |
| Sakin | 22 | 57 | 285 | 44 |
| Kızgın | 25 | 5 | 43 | 414 |

## Yöntem ve sınırlar

- Tek kayıttan üç sürüm üretildi. Kırpılmadan 16 kHz'e dönüştürülen ses, sessizlikleri kırpılıp genliği düzenlenmiş ses ve bu temiz sesin iki ucuna 150 ms sessizlik eklenen sürüm. Base çıktılarının zaman ortalaması ve standart sapması birleştirildi. Seçilen sürümlerin özellikleri ortalandı, her kaydın kendi vektör ortalaması çıkarıldı ve L2 normalizasyonu uygulandı.
- HuBERT'in 2, 4, 6, 9 ve 12. katmanlarının zaman ortalaması ve standart sapması katman bazında L2 ile normalize edildi. Sabit kodlayıcıların özellikleri ağırlıkların karekökleriyle ölçeklenerek birleştirildi. Birim vektörler için çekirdek exp(−0,25 × (1 − kosinüs benzerliği)), ridge katsayısı 0,25. Sınıf çıktıları karar skorudur.
- Dış turdaki beş eğitim konuşmacısının her biri sırayla iç doğrulamada ayrıldı. Altı ses birleşimi ve altı HuBERT ağırlığı (0 ile 0,5 arası 0,1 adımla) karşılaştırıldı. Önce doğru sayısı, eşitlikte düşük ortalama kare hata kullanıldı. Dış konuşmacı seçime dahil edilmedi. 1234 için üç sürüm, diğerleri için sessizlik eklenmiş ve kırpılmamış sürümler seçildi. HuBERT ağırlığı 6783 için 0,4 ve diğerleri için 0,5 oldu.
- Mimari, çekirdek parametreleri ve aday kümesi aynı veri üzerinde yapılan geliştirme deneylerinden etkilendi. %80,92 dış sonuçlar arasındaki en yüksek sabit ayardır. Yeni ve bağımsız bir veri kümesindeki başarı henüz bilinmiyor. Altı kişiyle istatistiksel üstünlük çıkarımı yapılmadı.
- Ana tahminlerin geldiği iki deneyin tüm dış skorları yeniden hesaplandı. Her iki deney için her dış konuşmacıdan birer WAV dosyası doğrudan kodlanarak aynı kayıtların skorlarıyla karşılaştırıldı. Tam veri modeli dış testte kullanılmadı.

## Yeniden üretim

SER dizininde, önceki temiz veri ve kodlayıcı önbellekleriyle aşağıdaki komutlar çalışır. Eğitim komutları yeni çıktı dizinleri ister. Var olan sonuçları korumak için tamamlanmış dizinler yeniden kullanılmaz.

```sh
.venv/bin/python stage14_views.py pad original
.venv/bin/python stage14_final.py runs/stage14-single-clean clean
.venv/bin/python stage14_final.py runs/stage14-single-original original
.venv/bin/python stage14_final.py runs/stage14-final clean pad
.venv/bin/python stage14_final.py runs/stage14-raw-pair clean original
.venv/bin/python stage14_final.py runs/stage14-pad-raw pad original
.venv/bin/python stage14_final.py runs/stage14-original clean pad original
.venv/bin/python stage14_select.py
.venv/bin/python stage14_audio.py runs/stage14-original --verify
.venv/bin/python stage14_audio.py runs/stage14-pad-raw --verify
```

[Ölçütler](runs/stage14-selection/report.json) ve [kayıt tahminleri](runs/stage14-selection/predictions.csv) iç seçimli değerlendirmeye aittir. [İki sürümlü model](runs/stage14-pad-raw/report.json) için 0.5 sütunu eşit ağırlıklı sabit ayarı verir. Kullanımda bu dizindeki nested.npz ve features.npz ile yerel kodlayıcılar gerekir. Tüm veride tekrarlanan ağırlık seçimi de bu iki sürüm için 0,5 verdi. Kırpılmamış WAV ile tek kayıt tahmini aşağıdaki şekilde alınır.

```sh
.venv/bin/python stage14_audio.py runs/stage14-pad-raw kayit.wav
```
