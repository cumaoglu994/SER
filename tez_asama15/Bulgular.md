# Türkçe konuşmada duygu tanıma — Bulgular ve tartışma

## Yeni konuşmacılarda doğruluk %80,58

TurEV-DB üzerinde her konuşmacı bir kez dış test için ayrıldı. Emotion2Vec+ Base ve HuBERT özelliklerini birleştiren model, 1.735 kaydın 1.398’ini doğru sınıflandırdı. Makro F1 0,8040, sınıf duyarlılıklarının ortalaması (UAR) %80,38 ve Cohen κ değeri 0,7397 oldu.

![Şekil 1. Dış kat tahminlerinden elde edilen doğruluklar. Üst panelde bir konuşmacı eğitim ve testte yer alabilir. Alt panelde test konuşmacısının hiçbir kaydı eğitimde kullanılmaz.](grafikler/01_protokoller.png)

Şekil 1. Dış kat tahminlerinden elde edilen doğruluklar. Üst panelde bir konuşmacı eğitim ve testte yer alabilir. Alt panelde test konuşmacısının hiçbir kaydı eğitimde kullanılmaz.

### Aynı veri, iki farklı değerlendirme sorusu

Beş katlı kayıt bazlı değerlendirmede RBF-SVM birleştiricisi %95,10 doğruluk verdi. Aynı yaklaşım, konuşmacı dışarıda bırakıldığında %47,15’e geriledi. Aradaki 47,95 yüzde puanlık fark, modelin yeni konuşmacılara aktarımını ayrıca ölçmenin önemini gösteriyor. Eğitim kümesinin büyüklüğü ve sınıf dağılımı da değiştiği için farkın tamamı konuşmacı kimliğiyle açıklanamaz.

Ana değerlendirmede her dış turun beş eğitim konuşmacısı arasında iç LOSO uygulandı. Altı ses hazırlama seçeneği ve altı HuBERT ağırlığı karşılaştırıldı. Ridge sınıflandırıcısı, tek bir kaydın farklı sürümlerini işledi. Test konuşmacısından ek kalibrasyon kaydı alınmadı.

Sabit 50/50 deneyinde kırpılmamış ses ve sessizlik eklenen sürüm kullanıldı. Base ile HuBERT eşit ağırlık aldığında %80,92 elde edildi. Bu ayar dış sonuçlar karşılaştırıldıktan sonra öne çıktığı için ana bulgu olarak iç seçimli %80,58 raporlandı.

## Altı konuşmacının beşinde artış

Önceki Center Loss modeli 1.346 kaydı doğru sınıflandırdı. Yeni yöntem 153 hatayı düzeltti ve önceki modelin doğru bildiği 101 kaydı yanlış sınıflandırdı. Net kazanç 52 kayıt, yani 3,00 yüzde puandı.

![Şekil 2. Her satır aynı test konuşmacısındaki iki modelin doğruluğunu gösterir. Sağ sütundaki farklar yuvarlanmamış değerlerden hesaplandı.](grafikler/02_konusmacilar.png)

Şekil 2. Her satır aynı test konuşmacısındaki iki modelin doğruluğunu gösterir. Sağ sütundaki farklar yuvarlanmamış değerlerden hesaplandı.

| Konuşmacı | Kayıt | Önceki (%) | Yeni (%) | Düzelen | Yeni hata |
|---|---|---|---|---|---|
| 1157 | 150 | 95,33 | 90,67 | 2 | 9 |
| 1234 | 328 | 70,43 | 78,35 | 43 | 17 |
| 1358 | 328 | 76,22 | 81,40 | 36 | 19 |
| 1984 | 328 | 78,05 | 79,88 | 26 | 20 |
| 6783 | 328 | 81,71 | 83,54 | 22 | 16 |
| 7895 | 273 | 72,53 | 73,99 | 24 | 20 |

### Kişi başına eşit ağırlık verildiğinde

Altı doğruluk değerinin aritmetik ortalaması %81,31 oldu. Ana sonuçta her kayda eşit ağırlık verildiği için %80,58 elde edildi. En yüksek doğruluğa sahip 1157 kodlu konuşmacının yalnızca üzgün ve kızgın kayıtları vardır. Bu kişinin sonucu dört sınıflı diğer konuşmacılarla aynı kapsamda yorumlanamaz.

Her seferinde bir konuşmacının tahminleri toplamdan çıkarıldığında doğruluk %79,62 ile %81,81 arasında değişti. Altı senaryonun ikisinde %80 eşiğinin altına inildi. Model yeniden eğitilmedi. Bu kontrol, örneklemin bileşimine duyarlılığı gösterir.

## En zor sınıf sakin konuşma

Sakin sınıfındaki 408 kaydın 285’i doğru tahmin edildi. Bu sınıfta F1 değeri 0,6966 oldu. Diğer üç sınıfta F1 değerleri 0,8391 ile 0,8427 arasında değişti.

![Şekil 3. Karışıklık matrislerinde her hücre kayıt sayısını ve gerçek sınıf içindeki yüzdesini gösterir. Renkler iki panelde aynı ölçeği kullanır.](grafikler/03_karisiklik.png)

Şekil 3. Karışıklık matrislerinde her hücre kayıt sayısını ve gerçek sınıf içindeki yüzdesini gösterir. Renkler iki panelde aynı ölçeği kullanır.

| Sınıf | Kayıt | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|---|
| Mutlu | 357 | 0,8451 | 0,8403 | 0,8427 |
| Üzgün | 483 | 0,8526 | 0,8261 | 0,8391 |
| Sakin | 408 | 0,6867 | 0,6985 | 0,6926 |
| Kızgın | 487 | 0,8330 | 0,8501 | 0,8415 |

### Hatalar hangi yönde değişti?

Model 64 üzgün kaydı sakin, 57 sakin kaydı üzgün olarak sınıflandırdı. Bu iki yön toplam 337 hatanın 121’ini (%35,91) oluşturdu. Önceki modelde aynı iki yönde 138 hata vardı. Sakin sınıfının doğru sayısı 257’den 285’e çıktı.

Her hata türü azalmadı. Kızgın kayıtların mutlu olarak tahmin edilme sayısı 16’dan 25’e çıktı. Bir sonraki hata incelemesinde bu iki karışıklık çiftinin örnekleri, konuşmacı ve sözcük dengesi korunarak dinlenebilir.

## Sınıf skorlarının ayırt etme gücü

Her duygu sırayla pozitif, kalan üç duygu negatif kabul edildi. Dış katların karar skorları birleştirildiğinde makro ROC-AUC 0,9443, sınıf bazlı ortalama kesinliklerin (AP) aritmetik ortalaması 0,8649 oldu.

![Şekil 4. Bire karşı diğerleri yöntemiyle ROC ve kesinlik–duyarlılık eğrileri. Kesikli gri köşegen rastgele sıralamayı gösterir. AP, basamaklı eğri üzerinden hesaplanmıştır.](grafikler/04_roc_pr.png)

Şekil 4. Bire karşı diğerleri yöntemiyle ROC ve kesinlik–duyarlılık eğrileri. Kesikli gri köşegen rastgele sıralamayı gösterir. AP, basamaklı eğri üzerinden hesaplanmıştır.

| Duygu | Sınıf payı (%) | ROC-AUC | AP |
|---|---|---|---|
| Mutlu | 20,58 | 0,9512 | 0,8943 |
| Üzgün | 27,84 | 0,9618 | 0,9163 |
| Sakin | 23,52 | 0,9034 | 0,7408 |
| Kızgın | 28,07 | 0,9608 | 0,9081 |

### Yüksek AUC nasıl yorumlanmalı?

Sakin sınıfında AP 0,7408 ile en düşük düzeydedir. Bu sonuç karışıklık matrisindeki güçlükle tutarlıdır. ROC-AUC, bir sınıfın örneklerinin diğerlerinden ne kadar iyi sıralandığını ölçer. Dört sınıf arasından en yüksek skoru seçerek elde edilen doğrulukla farklı soruları yanıtlar.

Karar skorları kalibre edilmiş olasılıklar değildir. Her dış kat ayrı bir modelden geldiği için skor ölçekleri farklılaşabilir. Bu eğriler betimleyici amaçla sunulmuştur.

## Gözlenen artışın belirsizliği

Yeni modelin doğruluğu çalışma örnekleminde %80 hedefini aştı. Konuşmacı düzeyindeki %95 bootstrap aralığı %77,59–%83,97 olduğundan, yeni bir konuşmacı grubunda da %80’in aşılacağı sonucuna varılamaz.

![Şekil 5. Noktalar gözlenen sonuçları, çizgiler konuşmacı kümeleriyle hesaplanan %95 yüzdelik aralıklarını gösterir. Dikey çizgiler üstte %80 hedefini, altta sıfır farkı gösterir.](grafikler/05_belirsizlik.png)

Şekil 5. Noktalar gözlenen sonuçları, çizgiler konuşmacı kümeleriyle hesaplanan %95 yüzdelik aralıklarını gösterir. Dikey çizgiler üstte %80 hedefini, altta sıfır farkı gösterir.

### Eşleştirilmiş karşılaştırma

Aynı kişinin tüm tahminleri birlikte tutularak iki modelin tahminleri konuşmacı düzeyinde yer değiştirdi. 64 olası işaret düzeninin 10’unda mutlak doğruluk farkı gözlenen kadar büyük veya daha büyüktü. İki yönlü p = 0,15625 bulundu. Bu bulgu %5 düzeyinde istatistiksel üstünlük için yeterli kanıt sağlamadı.

Altı kişilik gruptan, her seçimde aynı kişinin yeniden seçilebildiği altılı örneklemler oluşturuldu. Olası 46.656 sıralı örneklemin tamamında eşleştirilmiş doğruluk farkı hesaplandı. %95 yüzdelik aralığı +0,40 ile +5,47 puandı. Bu aralık ile işaret sınaması farklı varsayımlara dayanır. Altı kümede yüzdelik yöntemi belirsizliği eksik yansıtabilir.

### Tezde yorum sınırı

Analiz mevcut dış tahminlere koşulludur. Modeller her örneklemde yeniden eğitilmedi. Dış katların eğitim verileri örtüşür ve aynı altı konuşmacı geliştirme boyunca tekrar kullanılmıştır. İşaret sınaması da konuşmacılar arasında bağımsız işaret değişimini varsayar. Sonuçlar keşifseldir. Doğrulama için önceden sabitlenmiş bir model ve yeni konuşmacılar gerekir.
