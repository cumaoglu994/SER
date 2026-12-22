# Dört akustik modelle Stacking

Deney dizini `runs/20261222-181939-stack-record`. TurEV-DB içindeki aynı 1.735 kayıtta, 1.582 hazır akustik özellik ve önceki beş kayıt katı kullanıldı. Her satırdaki beş sayı, her biri 347 kayıttan oluşan test katlarında doğru sınıflandırma sayılarıdır.

| Yöntem | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 | Toplam | Doğruluk | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 308 | 313 | 309 | 312 | 318 | 1560 | %89,91 | 0,8959 |
| XGBoost | 316 | 312 | 309 | 311 | 321 | 1569 | %90,43 | 0,9026 |
| LightGBM | 320 | 316 | 309 | 316 | 320 | 1581 | %91,12 | 0,9090 |
| HGB | 319 | 316 | 308 | 318 | 316 | 1577 | %90,89 | 0,9071 |
| Stacking | 319 | 316 | 308 | 319 | 326 | 1588 | %91,53 | 0,9131 |
| Logaritmik Stacking | 319 | 317 | 313 | 321 | 319 | 1589 | %91,59 | 0,9142 |

Her dış eğitim kümesinde üç iç kat kullanılarak dört modelin sınıf olasılıkları üretildi. Üst modellerin girdisi 16 boyutludur. Standart sürüm ham olasılıklar, ikinci sürüm standartlaştırılmış logaritmik olasılıklar üzerinden lojistik regresyon kullanır. Her iki sürüm için aynı taban tahminleri kullanıldı. Ayrıntılar EGITIM.md ve deney dizinindeki config.json dosyasındadır.

## Hedef ve hata analizi

Logaritmik sürüm önceki yedi tohumlu HGB sonucuna kıyasla 30 hatayı düzeltti ve 22 yeni hata yaptı. Net kazanç 8 kayıt veya 0,46 yüzde puan. Standart Stacking ile fark tek kayıttır. %93 üzeri için gereken 1.614 doğru tahmine 25 kayıt kaldı.

Dört taban model 87 kayıtta birlikte yanıldı. Logaritmik sürümdeki 146 hatanın 63'ü sakin ve üzgün arasında. Üzgün 30 kez sakin, sakin 33 kez üzgün tahmin edildi. Sonraki deneyde ön eğitimli ses kodlayıcısının bu ortak hataları azaltıp azaltmadığı incelenebilir.

## Yorum sınırları

HGB ayarları ikinci aşamada tüm veri üzerinde yapılan seçimden alındı. Bu aşamada HGB tek tohumla kullanıldı. Dış katlar önceki model geliştirme aşamalarında da incelendi. Üst modellerin eğitiminde dış test tahminleri kullanılmadı ancak sonuçlar bağımsız bir nihai test olarak yorumlanmamalıdır. Aynı konuşmacılar eğitim ve testte yer alır. İki Stacking sürümü arasındaki fark için istatistiksel üstünlük iddiası yoktur.
