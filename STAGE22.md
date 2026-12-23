# Aşama 22 · Türkçe konuşmada dört duygunun tanınması

## Bulgular

**Konuşmacı dışarıda bırakılarak yapılan ana deneyde 1.735 kaydın 1.443'ü doğru sınıflandı (%83,17).** Makro F1 0,8317 ve UAR %83,12 oldu. %85'i geçmek için 32 ek doğru tahmin gerekiyor.

| Yöntem | Doğru | Doğruluk | Makro F1 | Sakin ve üzgün arasındaki hata |
|---|---:|---:|---:|---:|
| Aşama 14 sabit kontrol | 1.404 | %80,92 | 0,8074 | 119 |
| WavLM Large | 997 | %57,46 | 0,5264 | 262 |
| XLS-R 300M | 1.087 | %62,65 | 0,6014 | 247 |
| Emotion2Vec+ Large, HuBERT ve WavLM | 1.194 | %68,82 | 0,6748 | 194 |
| İç seçimli SVM | 1.412 | %81,38 | 0,8134 | 120 |
| İç seçimli dört sınıflı model | 1.442 | %83,11 | 0,8316 | 105 |
| İkili model her uygun kayıtta açık | 1.438 | %82,88 | 0,8289 | 109 |
| İç seçimle açılan ikili model dahil | 1.443 | %83,17 | 0,8317 | 104 |

İlk dört satır aynı ridge katsayısıyla (0,25) karşılaştırılır. Ana deneyde altı turun tamamında Emotion2Vec+ Base ve Large, HuBERT, WavLM Large ve XLS-R 300M birlikte, eşit ağırlıkla seçildi. Beş turda ridge katsayısı 0,04, 6783 için 0,25 oldu. Dört sınıflı model tek başına 38 ek doğru sağladı. İkili sınıflandırıcı sadece 6783 turunda iç seçimden geçti. Bu turda 128 kayıtta çalıştı ve net bir doğru daha kazandırdı.

Sabit kontrole karşı 71 hata düzeldi, 32 yeni hata oluştu. Net kazanç mutluda 11, üzgünde 3, sakinde 19, kızgında 6 kayıttır. Sakin ve üzgün arasındaki 104 hatanın 62'si üzgünden sakine, 42'si sakinden üzgüne oldu.

| Konuşmacı | Kayıt | Kontrol doğru | Aşama 22 doğru | Değişim |
|---|---:|---:|---:|---:|
| 1157 | 150 | 136 | 146 | +10 |
| 1234 | 328 | 263 | 272 | +9 |
| 1358 | 328 | 267 | 265 | −2 |
| 1984 | 328 | 262 | 273 | +11 |
| 6783 | 328 | 274 | 278 | +4 |
| 7895 | 273 | 202 | 209 | +7 |

## Deney düzeni

[TurEV-DB](https://aclanthology.org/2020.sltu-1.52/) içindeki 1.735 farklı Türkçe kaydın tamamı kullanılır. Sınıflar mutlu, üzgün, sakin ve kızgındır. Birincil hedef, her tahminde yalnızca tek ses kaydı kullanarak toplam doğrulukta %85'i aşmaktır. Bu eşik en az 1.475 doğru tahmin gerektirir. Altı konuşmacının her biri bir defa test için ayrılır. Test konuşmacısından etiketli veya etiketsiz ek kalibrasyon kaydı alınmaz. İngilizce veri eklemenin etkisini inceleyen Aşama 21'den farklı olarak bu deneyde sınıflandırıcılar yalnızca Türkçe eğitim konuşmacılarıyla öğrenir.

### Ses temsilleri

[Microsoft WavLM Large](https://huggingface.co/microsoft/wavlm-large/tree/c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c) ve [Meta XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m/tree/1a640f32ac3e39899438a2931f9924c02f080a54) ağırlıkları sabit tutulur. İndirme betiğinde sürümler ve SHA-256 değerleri sabitlenmiştir. XLS-R'nin ön eğitim görevine ait kuantalama ve izdüşüm katmanları kullanılmaz. Ses kodlayıcısında eksik ağırlık varsa çalışma durur.

Sesler 16 kHz tek kanallıdır. Her sinyal kendi ortalama ve varyansıyla standartlaştırılır. Yalnızca eşit uzunluktaki sesler birlikte işlenir. 3, 6, 9, 12, 15, 18, 21 ve 24. katmanların zaman ortalaması ve standart sapması birleştirilir. Her katmana L2 normalizasyonu uygulanır. Her konuşmacıdan bir kayıt ayrıca tek başına kodlanarak toplu hesaplamayla karşılaştırılır.

- WavLM ve XLS-R için sekiz katmanın tümü, erken (3–6), orta (9–18), son (21–24) katman grupları ve yalnız standart sapma karşılaştırılır.
- Önceki aşamalarda çıkarılmış [Emotion2Vec+ Large](https://huggingface.co/Voldorn/emotion2vec-plus-large-onnx) çerçeveleri zaman ortalaması ve standart sapmasıyla özetlenir. [HuBERT Base](https://huggingface.co/facebook/hubert-base-ls960) için 2, 4, 6, 9 ve 12. katmanlar korunur. Aşama 14 sabit kontrol modeli Emotion2Vec+ Base ile HuBERT'e eşit ağırlık verir.
- Birleşimlerde ses temsillerinin kosinüs benzerlikleri ortalanır. Adında control_wavlm veya control_xlsr bulunan ayarlarda yeni kodlayıcı %25, kontrol %75 ağırlık alır. control_plus kontrol modeline %70, Large, WavLM ve XLS-R'ye ayrı ayrı %10 ağırlık verir. Diğer birleşimler eşit ağırlıklıdır.

### Model seçimi ve ikinci sınıflandırıcı

Her dış turda kalan beş kişi sırayla iç doğrulamada ayrılır. İç model eğitiminde dört konuşmacı kullanılır. 22 temsil ve üç ridge katsayısı (0,25, 0,04 ve 1) ile 66 aday değerlendirilir. Çekirdek exp(−0,25 × (1 − kosinüs benzerliği)) biçimindedir. Dört sınıflı ana model en fazla iç doğru tahminle seçilir. Eşitlikte düşük ortalama kare hata, ardından sabit aday sırası kullanılır.

Ayrı bir ikili sınıflandırıcı yalnızca eğitimdeki sakin ve üzgün kayıtlarıyla öğrenir. Ana modelin en yüksek iki skoru bu iki sınıfa aitse ikili sınıflandırıcı aralarında karar verebilir. Bu geçiş gerçek etikete bakmaz. İç doğrulamada toplam doğru sayısını en çok artıran ikili aday seçilir. Kazanç yoksa ikinci sınıflandırıcı o turda kapatılır. Dış testte seçilen ayarlarla beş eğitim konuşmacısının tamamı kullanılır.

- nested_main yalnızca seçilen dört sınıflı modeldir.
- nested_expert seçilen ikili sınıflandırıcıyı uygun görülen her duygu çiftinde, iç doğrulama kazancına bakmadan çalıştırır.
- nested birincil sonuçtur. İkili sınıflandırıcı yalnızca iç doğrulamada fayda sağladığı turlarda kullanılabilir.
- Ek SVM deneyi kontrol, WavLM, XLS-R, Large + HuBERT + WavLM, beş kodlayıcı ve control_plus temsilleriyle C = 2, 20 ve 100 değerlerini karşılaştırır. 18 ayardan seçim yine iç doğrulama doğru sayısıyla yapılır.

Ölçütler tüm dış tahminler birleştirilerek hesaplanır. UAR sınıf duyarlılıklarının ortalamasıdır. Karışıklık matrisinde satırlar gerçek sınıfı, sütunlar tahmini belirtir. Sıra mutlu, üzgün, sakin ve kızgındır. Aynı altı kişinin daha önceki geliştirme aşamalarında tekrar kullanılması, sözcüklerin ortak olması ve ön eğitim verilerinin örtüşme durumunun bilinmemesi nedeniyle sonuçlar keşifseldir. Yeni konuşmacılarda doğal cümle başarısı ölçülmemiştir.

## Ek aramalar

İlk sonuçlardan sonra iki keşif deneyi yapıldı. Bu aramalarda ridge katsayıları 0,04, 0,015, 0,005 ve 0,10 oldu. Her aramada model ve ikili sınıflandırıcı seçimi yeniden iç doğrulamada yapıldı. Dış sonuçları gördükten sonra en yüksek sabit değeri seçmek iyimser bir tahmine yol açabileceği için bu değer ana sonuç olarak kullanılmadı.

1. [Ağırlık ve katman araması](tez_asama22/tune.json) 23 temsil ve dört katsayıyı kapsadı. İç seçim 1.432 doğru (%82,54) verdi. Dış sonuçlarda XLS-R'ye diğer kodlayıcıların her birinin dört katı ağırlık verildiğinde 1.448 doğru (%83,46) gözlendi. Bu ayarda XLS-R'nin toplam ağırlığı %50'dir.
2. Kırpılmamış özgün sesler 16 kHz'e dönüştürülerek Emotion2Vec+ Large ile yeniden kodlandı. Yalnız özgün sesin ve temiz sesle ortalanan temsilin farklı birleşimleri, eşit ağırlıklı kontrol dahil toplam 60 ayarla sınandı. [İç seçimli sonuç](tez_asama22/original.json) 1.436 doğru (%82,77) verdi. Kırpılmamış ve temiz sesleri ortalayıp XLS-R ağırlığını iki katına çıkaran sabit ayar 1.448 doğru (%83,46) ile ilk aramanın en yüksek sabit sonucuna eşit oldu.

## Yeniden çalıştırma

SER dizininde mevcut Python ortamı, temiz sesler, Aşama 10 Large özellikleri ve Aşama 14 pad-raw dosyaları gereklidir. Kırpılmamış seslerle ek arama için TurEV-DB özgün WAV dosyaları ve Aşama 10 yerel ONNX modeli de gerekir. İlk komut mevcut model dosyalarını doğrular ve eksikleri indirir. İkinci komut hazır özellikleri kullanır, eksikse üretir ve bütün deneyleri doğrular.

```sh
sh download_stage22.sh
sh run_stage22.sh
```

[Sonuçlar](tez_asama22/scores.csv) · [Konuşmacılar](tez_asama22/speakers.csv) · [Tahminler](tez_asama22/predictions.csv) · [İç seçim](tez_asama22/inner.csv) · [Karışıklık matrisleri](tez_asama22/metrics.json) · [SVM](tez_asama22/svm.json)
