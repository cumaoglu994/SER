# Türkçe duygu tanımada konuşmacı bağımsız değerlendirme

## Bulgular

TurEV-DB üzerindeki 76 girdili RBF-SVM birleştirme modelinin doğruluğu kayıt bazlı beş katlı değerlendirmede %95,10 (1.650/1.735), konuşmacı bağımsız altı katlı değerlendirmede %47,15 (818/1.735) bulundu. Aynı kayıtlar üzerinde protokoller arasındaki fark 47,95 yüzde puandır. Modelin daha önce görmediği kişilere aktarımında belirgin bir performans kaybı vardır. Bu farkın ne kadarının konuşmacıya özgü ipuçlarından, ne kadarının kişi başına sınıf dağılımı ve eğitim kümesinin değişmesinden kaynaklandığı bu deneyden ayrı ayrı belirlenemez.

Her konuşmacıya eşit ağırlık verildiğinde doğruluk %48,81 oldu. Tüm dış tahminlerin birleştirilmesiyle Macro F1 0,4389 ve sınıf duyarlılıklarının ortalaması (UAR) %45,74 bulundu.

| Dışarıda kalan kişi | Eğitim | Test | Doğru | LOSO doğruluğu | Aynı kişinin önceki kayıt bazlı doğruluğu |
|---|---:|---:|---:|---:|---:|
| 1157 | 1.585 | 150 | 103 | %68,67 | %100,00 |
| 1234 | 1.407 | 328 | 154 | %46,95 | %94,51 |
| 1358 | 1.407 | 328 | 135 | %41,16 | %98,78 |
| 1984 | 1.407 | 328 | 171 | %52,13 | %89,02 |
| 6783 | 1.407 | 328 | 154 | %46,95 | %98,78 |
| 7895 | 1.462 | 273 | 101 | %37,00 | %91,58 |

1157 için yalnızca 73 üzgün ve 77 kızgın kayıt vardır. 7895 için mutlu örnek sayısı 29'dur. Diğer dört konuşmacının her sınıfta 82 kaydı vardır. Altı kişiyle sınırlı bu deney doğal Türkçe konuşmayı temsil eden bağımsız bir saha testi değildir.

## Hata analizi

Satırlar gerçek, sütunlar tahmin edilen sınıflardır.

| Sınıf | Mutlu | Üzgün | Sakin | Kızgın | Duyarlılık |
|---|---:|---:|---:|---:|---:|
| Mutlu | 163 | 28 | 7 | 159 | %45,66 |
| Üzgün | 53 | 279 | 108 | 43 | %57,76 |
| Sakin | 63 | 201 | 59 | 85 | %14,46 |
| Kızgın | 116 | 32 | 22 | 317 | %65,09 |

En sık tek yönlü hata sakin kayıtların üzgün sınıfına atanmasıdır (201/408). Sakin–üzgün ve mutlu–kızgın çiftlerindeki iki yönlü karışmalar birlikte 917 hatanın 584'ünü oluşturdu.

## Yöntem ve denetim

Dosya adlarının ilk sayısal bölümü konuşmacı kimliği olarak alındı. Her dış turda bir kişi tümüyle ayrıldı. Kalan beş kişinin her biri sırayla iç doğrulama için ayrılarak diğer dört kişiden öğrenilen modellerin skorları üretildi. Böylece üst model, eğitimde görmediği kayıtlara ilişkin taban model tahminlerini kullandı. Her dört kişilik eğitim kümesi dışarıda kalan iki kişinin sırasından bağımsız olduğu için 30 iç tur 15 eşsiz eğitim kümesiyle karşılandı. Dış tahminlerde ilgili beş kişiden öğrenilen taban modeller kullanıldı.

Her turda StandardScaler ve RBF-SVM (C=2, gamma=scale) yalnız iç kat tahminlerine uyarlandı. Girdi sırasıyla 16 ağaç, 24 akustik çekirdek, 32 HuBERT ve 4 LoRA skorudur. Önceki kayıt bazlı modelin tahminleri yalnız sonuç karşılaştırmasında kullanıldı. Aynı mimari ve önceden seçilen ayarlar korundu. Daha önce tüm veri üzerinde geliştirme yapılmış olması nedeniyle bu test yeni ve bağımsız bir veri kümesindeki doğrulamanın yerini tutmaz.

runs/20261222-190907-loso altında bulunan önceden hazırlanmış 42 taban skor dosyası kullanıldı. 21 eğitim kümesinde konuşmacı ve ses içeriği özeti çakışması kontrol edildi. 1358 dış turu ve 1358–7895 iç çifti için akustik ve LoRA eğitimleri yeniden çalıştırıldığında en büyük mutlak skor farkı sıfır çıktı. Altı üst model yeniden eğitildi ve ayrı test koduyla 1.735 tahminin tümü tekrar üretildi.

## Tekrarlama

SER dizininde yeni bir çıktı yolu seçin. Önceki özellik önbellekleri ve ortam gereklidir. Aşağıdaki ilk iki eğitim komutu yeni bir dizinde tüm taban modellerini yeniden eğitir.

```sh
out=runs/loso-yeni
sh stack_python.sh loso_train.py "$out" acoustic
python3 loso_train.py "$out" lora
python3 loso_evaluate.py "$out"
```

Raporlanan deneyin doğrulaması için `python3 -m unittest -v test_loso` çalıştırılır. Ayrı örnek eğitim kontrolleri için loso_replay.py dosyası aynı çıktı dizini ve acoustic veya lora argümanını kabul eder.
