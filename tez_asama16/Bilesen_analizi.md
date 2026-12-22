# Türkçe konuşmada duygu tanıma — Bileşen analizi

## En büyük kayıp Base çıkarılınca görüldü

TurEV-DB’de tek kayıtla duygu tanıyan model, konuşmacıların sırayla dışarıda tutulduğu altı katta 1.735 kaydın 1.398’ini doğru sınıflandırdı. Emotion2Vec+ Base dalı çıkarıldığında 558, HuBERT dalı çıkarıldığında 17 doğru tahmin kaybedildi. Her karşılaştırmada aynı kayıtlar kullanıldı.

![Şekil 1. Tam model ve tek kodlayıcılı modellerin dış kat doğruluğu. Tek dal kaldığında o dalın ağırlığı 1’e getirildi. Diğer ayarlar aynı tutuldu.](grafikler/01_kodlayicilar.png)

Şekil 1. Tam model ve tek kodlayıcılı modellerin dış kat doğruluğu. Tek dal kaldığında o dalın ağırlığı 1’e getirildi. Diğer ayarlar aynı tutuldu.

| Deney | Doğru | Doğruluk (%) | Makro F1 | Fark (puan) |
|---|---|---|---|---|
| Tam model | 1398 | 80,58 | 0,8040 | 0,00 |
| Base çıkarıldı | 840 | 48,41 | 0,4371 | +32,16 |
| HuBERT çıkarıldı | 1381 | 79,60 | 0,7943 | +0,98 |

### HuBERT’in katkısı konuşmacılara nasıl dağıldı?

Base dalına HuBERT eklendiğinde 29 hata düzeldi, 12 yeni hata oluştu. Beş kişide doğru sayısı arttı, birinde değişmedi. En büyük artış 7895 kodlu konuşmacıda gerçekleşti. Bu kişinin 273 kaydında doğru tahmin sayısı 195’ten 202’ye çıktı.

HuBERT tek başına %48,41 doğruluğa ulaştı. Bu sonuç, Base ile birlikte seçilmiş ayarların korunduğu deney için geçerlidir. HuBERT’in tek başına ulaşabileceği en yüksek performansı göstermez.

Okuma kılavuzu — Fark, tam modelin doğruluğundan karşılaştırılan modelin doğruluğu çıkarılarak hesaplandı. Pozitif değer, bileşen kaldırıldığında doğruluğun düştüğünü gösterir. Etkiler birbirine bağlı olduğu için farklar toplanamaz.

## Ses hazırlama ve zaman özetleri

Base dalında aynı kaydın kırpılmamış, temizlenmiş ve iki ucuna 150 ms sessizlik eklenmiş temiz sürümleri kullanıldı. İç doğrulama beş dış katta kırpılmamış ve dolgulu sesleri, bir katta üç sürümü birlikte seçti. HuBERT her zaman temiz sesi aldı.

![Şekil 2. Seçili deneylerde doğruluk farkı ve konuşmacı bazlı %95 bootstrap aralığı. Sıfır çizgisinin solunda kalan noktalar değiştirilen modelin daha çok doğru tahmin ürettiğini gösterir.](grafikler/02_farklar.png)

Şekil 2. Seçili deneylerde doğruluk farkı ve konuşmacı bazlı %95 bootstrap aralığı. Sıfır çizgisinin solunda kalan noktalar değiştirilen modelin daha çok doğru tahmin ürettiğini gösterir.

### Kırpılmamış sesin etkisi

Kırpılmamış sürüm çıkarıldığında altı konuşmacının tümünde doğruluk düştü. Net kayıp 56 kayıttı. Dolgulu sürüm çıkarıldığında kayıp 10, aynı sürümün yerine temiz ses verildiğinde beş kayıttı. İkinci karşılaştırma sürüm sayısını koruyarak sessizlik eklemenin etkisini sınar.

### Zaman ortalaması ve standart sapma

Her iki dalda zaman ortalaması kaldırıldığında 36, standart sapma kaldırıldığında 10 doğru tahmin kaybedildi. Ortalama ve standart sapmayı birlikte kullanmak bu modelde daha iyi sonuç verdi. Base merkezlemesi kaldırıldığında bir, kayıt bazlı L2 normalizasyonu değiştirildiğinde iki doğru tahmin kaybedildi.

## Etki duygu sınıfına göre değişiyor

Kırpılmamış sürüm çıkarıldığında en büyük duyarlılık kaybı üzgün sınıfında görüldü. Zaman ortalaması kaldırıldığında ise en büyük düşüş sakin sınıfındaydı. Bu farklar genel doğrulukta görülen değişimin hangi sınıflardan kaynaklandığını gösterir.

![Şekil 3. Tam model ile değiştirilen model arasındaki duyarlılık farkı (yüzde puan). Her sütunun paydası o duygunun gerçek kayıt sayısıdır. Turuncu hücrelerde değiştirilen model daha başarılıdır.](grafikler/03_duygular.png)

Şekil 3. Tam model ile değiştirilen model arasındaki duyarlılık farkı (yüzde puan). Her sütunun paydası o duygunun gerçek kayıt sayısıdır. Turuncu hücrelerde değiştirilen model daha başarılıdır.

### HuBERT hangi sınıflarda katkı sağladı?

| Duygu | Kayıt | Yalnız Base (%) | Tam model (%) | Ek doğru |
|---|---|---|---|---|
| Mutlu | 357 | 82,91 | 84,03 | 4 |
| Üzgün | 483 | 82,40 | 82,61 | 1 |
| Sakin | 408 | 68,87 | 69,85 | 4 |
| Kızgın | 487 | 83,37 | 85,01 | 8 |

HuBERT’in en belirgin katkısı kızgın sınıfında görüldü. Buna rağmen sınıf değiştiren hatalar tek yönde ilerlemedi. Örneğin standart sapmanın çıkarılması mutlu sınıfında duyarlılığı 1,96 puan düşürürken sakin sınıfında 0,49 puan artırdı.

Sınıf bazlı karşılaştırmalar betimleyicidir. Her sınıf için ayrı anlamlılık testi yapılmadı.

## Katman seçiminin etkisi sınırlı kaldı

HuBERT’in 2, 4, 6, 9 ve 12. katmanları iki deney dizisinde incelendi. İlkinde her seferinde bir katman çıkarıldı. İkincisinde HuBERT dalında tek bir katman bırakıldı. Her iki dizide Base dalı korundu ve HuBERT’in toplam ağırlığı etkin katmanlara eşit dağıtıldı.

![Şekil 4. Doğru tahmin sayısı farkı. Örneğin 9. katman çıkarıldığında tam modele göre dört ek kayıt doğru sınıflandırıldı. Tüm değişimler 1.735 kayıt üzerinden hesaplandı.](grafikler/04_katmanlar.png)

Şekil 4. Doğru tahmin sayısı farkı. Örneğin 9. katman çıkarıldığında tam modele göre dört ek kayıt doğru sınıflandırıldı. Tüm değişimler 1.735 kayıt üzerinden hesaplandı.

| Katman | Çıkarılınca (%) | Tek başına (%)¹ | Çıkarılınca değişen tahmin |
|---|---|---|---|
| 2 | 80,63 | 80,46 | 8 |
| 4 | 80,52 | 80,52 | 4 |
| 6 | 80,52 | 80,52 | 1 |
| 9 | 80,81 | 80,52 | 6 |
| 12 | 80,58 | 80,63 | 5 |

¹ Tek katman deneyi yalnızca HuBERT dalını sınırlar. Base dalındaki tüm seçili özellikler korunur.

### Daha basit bir model mümkün mü?

Yalnız 12. katmanı kullanmak 1.399 doğru tahminle tam modele çok yakın sonuç verdi. HuBERT özellik vektörü 7.680’den 1.536 boyuta indi. Son katmana ulaşmak için önceki katmanların yine hesaplanması gerektiğinden, bu deney çıkarım süresinin azaldığını kanıtlamaz.

Bir katman çıkarıldığında net değişim bir kayıp ile dört ek doğru arasında kaldı. Bu küçük farklar tek bir katmanın vazgeçilmez olduğu sonucunu desteklemiyor.

## Ayarlar yeniden seçilince sonuç değişti

Her dış katta diğer beş kişi arasında iç LOSO uygulandı. İlk karşılaştırmada tam modelin seçtiği kalan ayarlar korundu. İkinci karşılaştırmada kısıta uygun ses sürümleri ve HuBERT ağırlıkları iç doğrulama sonuçlarına göre yeniden seçildi.

![Şekil 5. Aynı değişikliğin iki seçim düzeninde tam modele göre etkisi. Dikey çizgi sıfır farkı gösterir. Doğrusal modelde iç eğitimler yeniden yapıldı.](grafikler/05_yeniden_secim.png)

Şekil 5. Aynı değişikliğin iki seçim düzeninde tam modele göre etkisi. Dikey çizgi sıfır farkı gösterir. Doğrusal modelde iç eğitimler yeniden yapıldı.

### Sınıflandırıcı ve düzenleme

Ridge düzenleme katsayısını 0,25’ten sıfıra indirmek 93 doğru tahmin kaybına yol açtı (%75,22). Doğrusal çekirdek, önceki ayarlarla %81,15 doğruluk verdi. Kendi iç seçiminden sonra %80,17’ye indi. Bu nedenle tezdeki ana sonuç %80,58 olarak korundu.

Kırpılmamış ses çıkarıldığında 3,23 puanlık kayıp yeniden seçimle 0,40 puana düştü. Eşit ağırlık kullanımı doğru sayısını değiştirmedi. Ağırlık seçiminin ek katkısı bu veri üzerinde gösterilemedi.

### İstatistiksel sınırlar ve tez sonucu

Konuşmacı düzeyindeki 64 işaret düzeniyle iki yönlü sınama yapıldı. En düşük ham p değeri 0,03125’ti. 38 karşılaştırma için Holm düzeltmesinden sonra hiçbir fark %5 düzeyinde anlamlı değildi. Altı konuşmacı ve örtüşen eğitim kümeleri çıkarımı sınırlar.

Bu örneklemde en büyük katkı Base dalından geldi. Ridge düzenlemesi ve zaman ortalaması korunmalı. HuBERT’in daha küçük ek katkısının genellenebilirliği bağımsız konuşmacılarda sınanmalıdır.

## Tüm karşılaştırmalar

İlk 28 satırda kalan ayarlar korunmuştur. Son 10 satırda iç seçim kısıta göre tekrarlanmıştır. Fark, tam modelin net doğru sayısı avantajını gösterir. p sütununda düzeltilmemiş iki yönlü değerler yer alır. Holm düzeltmesinden sonra tüm p değerleri 1,000 oldu.

| Deney | Doğru | Doğruluk (%) | F1 | Fark | p |
|---|---|---|---|---|---|
| Base çıkarıldı | 840 | 48,41 | 0,4371 | 558 | 0,0312 |
| HuBERT çıkarıldı | 1381 | 79,60 | 0,7943 | 17 | 0,0625 |
| Kırpılmamış sürüm çıkarıldı | 1342 | 77,35 | 0,7716 | 56 | 0,0312 |
| Dolgulu sürüm çıkarıldı | 1388 | 80,00 | 0,7985 | 10 | 0,3750 |
| Temiz sürüm çıkarıldı | 1404 | 80,92 | 0,8074 | -6 | 1,0000 |
| Dolgu yerine temiz ses | 1393 | 80,29 | 0,8004 | 5 | 0,8125 |
| Yalnız temiz sürüm | 1333 | 76,83 | 0,7632 | 65 | 0,1250 |
| Yalnız kırpılmamış sürüm | 1387 | 79,94 | 0,7977 | 11 | 0,3125 |
| Yalnız dolgulu sürüm | 1348 | 77,69 | 0,7752 | 50 | 0,0625 |
| Base merkezleme kaldırıldı | 1397 | 80,52 | 0,8035 | 1 | 1,0000 |
| Kayıt bazlı L2 kaldırıldı | 1396 | 80,46 | 0,8028 | 2 | 0,9062 |
| Zaman ortalaması çıkarıldı | 1362 | 78,50 | 0,7821 | 36 | 0,0625 |
| Standart sapma çıkarıldı | 1388 | 80,00 | 0,7977 | 10 | 0,3125 |
| Base standart sapması çıkarıldı | 1391 | 80,17 | 0,7998 | 7 | 0,5000 |
| HuBERT standart sapması çıkarıldı | 1399 | 80,63 | 0,8047 | -1 | 1,0000 |
| Ridge cezası kaldırıldı | 1305 | 75,22 | 0,7523 | 93 | 0,0625 |
| Doğrusal çekirdek | 1408 | 81,15 | 0,8095 | -10 | 0,3750 |
| Eşit ağırlık | 1398 | 80,58 | 0,8040 | 0 | 1,0000 |
| HuBERT katman 2 çıkarıldı | 1399 | 80,63 | 0,8047 | -1 | 1,0000 |
| HuBERT katman 4 çıkarıldı | 1397 | 80,52 | 0,8034 | 1 | 1,0000 |
| HuBERT katman 6 çıkarıldı | 1397 | 80,52 | 0,8033 | 1 | 1,0000 |
| HuBERT katman 9 çıkarıldı | 1402 | 80,81 | 0,8061 | -4 | 0,2500 |
| HuBERT katman 12 çıkarıldı | 1398 | 80,58 | 0,8040 | 0 | 1,0000 |
| HuBERT yalnız katman 2 | 1396 | 80,46 | 0,8026 | 2 | 0,6250 |
| HuBERT yalnız katman 4 | 1397 | 80,52 | 0,8034 | 1 | 1,0000 |
| HuBERT yalnız katman 6 | 1397 | 80,52 | 0,8034 | 1 | 1,0000 |
| HuBERT yalnız katman 9 | 1397 | 80,52 | 0,8032 | 1 | 1,0000 |
| HuBERT yalnız katman 12 | 1399 | 80,63 | 0,8047 | -1 | 1,0000 |
| İç seçim / HuBERT olmadan | 1378 | 79,42 | 0,7921 | 20 | 0,1250 |
| İç seçim / Yalnız temiz sürüm | 1334 | 76,89 | 0,7637 | 64 | 0,1250 |
| İç seçim / Yalnız kırpılmamış sürüm | 1380 | 79,54 | 0,7936 | 18 | 0,3125 |
| İç seçim / Dolgu ve kırpılmamış sürüm | 1399 | 80,63 | 0,8045 | -1 | 1,0000 |
| İç seçim / Eşit ağırlık | 1398 | 80,58 | 0,8040 | 0 | 1,0000 |
| İç seçim / Tek sürüm seçimi | 1380 | 79,54 | 0,7936 | 18 | 0,3125 |
| İç seçim / Dolgulu sürüm olmadan | 1395 | 80,40 | 0,8016 | 3 | 0,8125 |
| İç seçim / Kırpılmamış sürüm olmadan | 1391 | 80,17 | 0,7985 | 7 | 0,5000 |
| İç seçim / Temiz sürüm olmadan | 1399 | 80,63 | 0,8045 | -1 | 1,0000 |
| İç seçim / Doğrusal çekirdek, yeniden seçim | 1391 | 80,17 | 0,7996 | 7 | 0,5625 |
