# HistGradientBoosting deney sonuçları

Deney dizini `runs/20261222-181407-310200-hgb-opt-record`. Karşılaştırma dizini `runs/20261222-181111-081855-hgb-record`. İki çalıştırmada 1.735 kayıt, etiketler ve beş dış kat birebir eşleşti. Girdi TurEV-DB ile gelen 1.582 akustik özelliktir.

| Yöntem | Doğru | Doğruluk | Macro F1 |
|---|---:|---:|---:|
| Başlangıç | 1.568 | %90,37 | 0,9021 |
| İç doğrulamada seçilen tek HGB | 1.579 | %91,01 | 0,9082 |
| Yedi tohumun olasılık ortalaması | 1.581 | %91,12 | 0,9094 |

Her dış katın 1.388 eğitim kaydında üç iç katla 19 ayar karşılaştırıldı. Aşağıdaki her test katında 347 farklı kayıt bulunur. Son üç sütun doğru sayısıdır.

| Kat | Aday | Yineleme | Başlangıç | Tek | Ortalama |
|---|---:|---:|---:|---:|---:|
| 1 | 6 | 160 | 314 | 316 | 319 |
| 2 | 2 | 160 | 318 | 321 | 316 |
| 3 | 2 | 110 | 309 | 311 | 313 |
| 4 | 6 | 160 | 310 | 310 | 313 |
| 5 | 2 | 160 | 317 | 321 | 320 |

Başlangıca göre olasılık ortalaması 44 hatayı düzeltti, 31 yeni hataya yol açtı. Net kazanç 13 kayıt veya 0,75 yüzde puan. İkinci katta gerileme var. Tek modele göre yedi modelin ek kazancı iki kayıt. İstatistiksel üstünlük iddiası kurulmadı. %93'ü aşmak için en az 1.614 doğru gerekiyor.

## Hata matrisi

Satırlar gerçek sınıfı, sütunlar tahmini gösterir.

| Sınıf | Mutlu | Üzgün | Sakin | Kızgın |
|---|---:|---:|---:|---:|
| Mutlu | 311 | 11 | 15 | 20 |
| Üzgün | 5 | 443 | 30 | 5 |
| Sakin | 2 | 36 | 362 | 8 |
| Kızgın | 14 | 2 | 6 | 465 |

154 hatanın 66'sı sakin ve üzgün sınıfları arasındadır. Sonraki deneyde ses perdesi ve enerji değişiminin zamansal özelliklerini mevcut temsil ile birlikte, aynı katlarda incelemek uygun olur.

## Kullanım modeli

Tüm veride üç katlı seçimle aday 2 ve 160 yineleme seçildi. Öğrenme oranı 0,12, en fazla 15 yaprak, L2 0,05, özellik oranı 0,08, yaprak başına en az 10 örnek, 32 kutu ve tohumlar 42–48. full_model.joblib tam veriyle eğitildi. Yukarıdaki puanlar dış katlarda eğitilen modellerin tahminleridir. Aynı konuşmacılar eğitim ve testte bulunabilir. Yeni konuşmacı performansı ve bağımsız bir dış veri kümesi bu deneyde değerlendirilmedi.
