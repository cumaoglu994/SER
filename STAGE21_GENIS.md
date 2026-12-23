# Aşama 21 · CREMA-D genişletilmiş deney

## Araştırma sorusu

CREMA-D'deki ortak duyguların tamamı eğitime katıldığında, daha önce hiç duyulmamış bir Türkçe konuşmacının tek bir sözcüğünden dört duygu hangi doğrulukla tahmin edilebilir? Birincil ölçüt 1.735 test tahmininde toplam doğru oranıdır. %85'i aşmak için en az 1.475 doğru gerekir. Karşılaştırma noktası sabit ağırlıklı modelin 1.404 doğru tahminidir. Tezdeki Aşama 14 iç seçimli %80,58 farklı bir protokoldür.

## Bulgular

**Yeni konuşmacılarda dört duygulu ana deney %80,52 doğruluk verdi.** İç seçimle 1.397 doğru tahmin elde edildi. %85'i geçmek için 78 ek doğru tahmin gerekiyordu. Mevcut sabit Türkçe modelin yerini almayı destekleyen bir sonuç elde edilmedi.

| Dört sınıflı Türkçe değerlendirme | Doğru / 1.735 | Doğruluk | Makro F1 |
|---|---:|---:|---:|
| Yalnız Türkçe, sabit kontrol | 1.404 | %80,92 | 0,8074 |
| İlk pilot, 819 İngilizce ek kayıt | 1.402 | %80,81 | 0,8043 |
| 3.809 ek kayıt, birim ağırlık | 1.384 | %79,77 | 0,7917 |
| İç doğrulama ile seçilen model | 1.397 | %80,52 | 0,8037 |
| Dış sonuçlarda en yüksek sabit ayar, keşif amaçlı | 1.415 | %81,56 | 0,8129 |

Birim ağırlıkla tüm kayıtları eklemek 35 hatayı düzeltti ve 55 yeni hataya yol açtı. Mutluda 18, üzgünde 9 ek doğru elde edildi. Sakin sınıfında 40, kızgında 7 doğru kaybedildi. İngilizce ek veride sakin sınıfının bulunmaması olası bir açıklamadır. Bu deney tek başına nedeni belirlemez.

Dış sonuçlar incelendiğinde en fazla doğru tahmini veren ayar İngilizce kayıtlara 0,25 ağırlık verip Türkçe sınıfları eğitim katındaki sıklıklarına göre dengeledi (quarter_balanced). Kontrole göre 37 hatayı düzeltti ve 26 yeni hataya yol açtı. Sakin sınıfının toplam doğru sayısı korundu. Bu ayar dış sonuçlara bakılarak öne çıkarıldığından %81,56 bağımsız bir başarı tahmini değildir. [Aday sonuçları](tez_asama21_genis/adaylar.csv)

### Konuşmacıya göre doğru tahmin sayısı

| Konuşmacı | Kayıt | Türkçe kontrol | Birim ağırlıkla birleşik | İç seçimli |
|---|---:|---:|---:|---:|
| 1157 | 150 | 136 | 138 | 139 |
| 1234 | 328 | 263 | 269 | 255 |
| 1358 | 328 | 267 | 267 | 262 |
| 1984 | 328 | 262 | 261 | 265 |
| 6783 | 328 | 274 | 251 | 274 |
| 7895 | 273 | 202 | 198 | 202 |

İç seçimde altı turun beşinde İngilizce ek veri içeren ayarlar, 7895 için yalnız Türkçe kontrol seçildi. Kontrole göre iki kişide iyileşme, iki kişide düşüş görüldü ve iki kişinin doğru sayısı değişmedi.

### Diğer sonuçlar

- SVM doğruluğu Türkçe kontrolde %80,29, birim ağırlıkla birleşik eğitimde %79,08, dinleyici oylarına göre ağırlıklandırıldığında %79,94 oldu.
- Üç duygulu Türkçe testte kontrol %90,05, birleşik eğitim %89,90, yalnız İngilizce eğitim %86,81 verdi. İngilizce testte yalnız Türkçe eğitim %95,72 ve İngilizce konuşmacı dışlamalı kontrol %97,37 verdi. Sakin sınıfı dışlandığı için bunlar dört duygu hedefini karşılamaz.
- 32 etiketsiz referansla doğruluk Türkçe kontrolde %80,69, birim ağırlıkla birleşik eğitimde %78,67 ve iç seçimde %79,54 oldu. 32 etiketli referansla kişiselleştirmede sırasıyla %82,88, %82,42 ve %82,71 elde edildi. Etiketli referanslar aynı konuşmacıdan geldiği için bu sonuçlar konuşmacı bağımsız tabloya eklenmedi.

## Veri seçimi

[CREMA-D kaynağı ve dosya denetimi](STAGE21.md) pilotla aynıdır. 7.442 WAV içinde mutlu, üzgün ve kızgın hedeflerinin her birinde 1.271 kayıt bulunur. Farklı etiketli üç kopya çiftinin ortak sınıflara düşen üç kaydı ile sabit sinyalli bir üzgün kayıt çıkarıldı. 91 oyuncunun 12 cümlesinde 1.270 mutlu, 1.269 üzgün ve 1.270 kızgın olmak üzere toplam 3.809 kayıt kaldı. Bunların 819'u pilotta yer almıştı. Nötr, korku ve iğrenme dört sınıfa baştan eşlenmedi. İngilizce nötr sesler Türkçe sakin sınıfına eklenmedi.

Her dış turda TurEV-DB konuşmacılarından birinin bütün kayıtları test için ayrıldı. Geri kalan beş Türkçe konuşmacı ve modele göre CREMA-D eğitimde kullanıldı. RAVDESS ve sentetik veriler kapsam dışıdır. Altı konuşmacı aynı geliştirme sürecinde birçok kez değerlendirildiğinden sonuçlar keşifseldir. Ön eğitim kaynaklarıyla olası örtüşmeler bilinmiyor. Türkçe test sözcüklerden oluşur, doğal cümlelere genelleme ölçülmez.

## Ana deney

Her kayıt için Emotion2Vec+ Base ve HuBERT özellikleri Aşama 17'deki yöntemle üretildi. Kodlayıcılar donduruldu. İlk kontrol Türkçe veride sabit %50/%50 temsili kullanır. İkinci kontrol aynı ayarda tüm İngilizce kayıtları birim ağırlıkla ekler.

İç doğrulamada yalnız Türkçe kontrol ve İngilizce veri içeren 45 ayar karşılaştırıldı. Her dış turda eğitimdeki beş kişinin her biri sırayla iç doğrulama için ayrıldı. Öncelik iç doğrulamada toplam doğru sayısı, eşitlikte düşük ortalama kare hata, yine eşitlikte ayar adının alfabetik sırasıdır. Dış sonuç tablosundaki en yüksek değeri seçmek bu yöntemden farklıdır. Hiçbir test konuşmacısının etiketi ana modelin eğitim veya seçiminde kullanılmaz.

| İngilizce veri ayarı | Kayıt başına ağırlık | Diğer değişiklik |
|---|---:|---|
| full | 1 | Sabit kontrolle aynı temsil |
| quarter | 0,25 | Aynı temsil |
| light | 0,05 | Aynı temsil |
| votes | 0,25 × güven | Dinleyici oyları |
| votes_full | 1 × güven | Dinleyici oyları |
| speaker_intercepts | 0,25 | Konuşmacı etkisi |
| speaker_votes | 0,25 × güven | Konuşmacı etkisi ve oylar |
| more_hubert | 0,25 | HuBERT ağırlığı %75 |
| more_base | 0,25 | HuBERT ağırlığı %25 |

Güven katsayısı 0,2 + 0,8 × hedef duygunun ses oylarındaki payıdır. Tüm İngilizce örnekler pozitif ağırlık taşır. Konuşmacı etkisi kullanılan modellerde aynı eğitim konuşmacısına ait kayıtların çekirdek benzerliğine 0,1 eklenir. Farklı kişiler arasında bu ek terim sıfırdır. Türkçe ve İngilizce konuşmacı kimlikleri ayrı tutulur.

Her satır beş Türkçe ayarla denenir. Standart ridge katsayısı 0,25'tir. Diğer seçenekler eğitim katındaki sınıf sıklıklarının tersiyle dengeleme, sakin örneklere 1,5 kat ağırlık, katsayıyı 0,75'e çıkarma veya 0,08'e düşürmedir. İngilizce blokta ridge değeri 0,25'in örnek ağırlığına bölümüdür. RBF gama 0,25'tir. İngilizce blok Schur tümleyeni ile bir kez çözülür. Tam matrisle eşdeğerlik ayrıca denetlenir.

## Ek deneyler

- Destek vektör makinelerinde aynı çekirdek ve C=10 kullanılır. Türkçe kontrol, birim ağırlıklı birleşim ve 0,25 × güven ağırlıklı birleşim karşılaştırılır. Bu sonuçlar iç seçim havuzunda değildir.
- Üç sınıflı aktarım deneyi mutlu, üzgün ve kızgın için pilotu tekrarlar. 408 Türkçe sakin kayıt bu ek karşılaştırmada yer almaz. İngilizce testin kontrolünde her oyuncu sırayla dışarıda tutulur. Grup dışlama formülü ile açık yeniden eğitimin eşdeğerliği kontrol edilir.
- Kalibrasyon ve kişiselleştirme ayrı koşullardır. Her kişinin sözcük grupları etiketleri kullanmadan beş bölüme ayrılır. Bir bölüme ilişkin 32 referans kayıt, aynı kişinin diğer bölümlerinden ses özet değerine göre sıralanarak seçilir. Tahmin edilen kaydın kendisi ve aynı sözcüğün başka seslendirmeleri referanslara giremez. Her bölüme farklı referanslar düşebilir. Tüm test tahminleri için tek bir sabit kayıt seti varsayılmaz.
- Etiketsiz koşulda referansların ortalama sınıf skorlarının 0,25'ten farkının %75'i tahminlerden çıkarılır. Kişiselleştirmede aynı 32 örneğin gerçek sınıfları da kullanılarak ilk tahminin hatasına merkezlenmiş doğrusal ridge düzeltmesi uygulanır. Bu iki koşul da yeni konuşmacıdan yalnız bir ses kaydı alınabilen ana deneyden ayrıdır. Kişiselleştirme konuşmacı bağımsız sonuç değildir.

## Tekrar çalıştırma ve denetim

SER dizininde önceki pilotun özellik dosyaları, CREMA-D ses arşivi, yerel kodlayıcılar ve Aşama 14 kayıtları gerekir. Mevcut pilotun dosyaları korunur. Ek özellikler runs/stage21/expanded altında oyuncu bazında saklanır. Kodlayıcı veya ses ön işleme yöntemi değişirse pilot ve ek özellikler birlikte yenilenmelidir.

```sh
sh run_stage21_full.sh
```

[Ölçütler](tez_asama21_genis/metrics.json) · [Konuşmacılar](tez_asama21_genis/speakers.csv) · [İç doğrulama](tez_asama21_genis/inner.csv) · [Tahminler](tez_asama21_genis/predictions.csv) · [İngilizce kayıt listesi](tez_asama21_genis/cremad.csv) · [SVM](tez_asama21_genis/svm.json) · [Aktarım](tez_asama21_genis/transfer.json) · [Kalibrasyon](tez_asama21_genis/calibrated.json)

Karışıklık matrislerinde satırlar gerçek etiketleri, sütunlar tahminleri gösterir. Dört sınıfın sırası mutlu, üzgün, sakin, kızgındır. UAR sınıf duyarlılıklarının aritmetik ortalamasıdır.
