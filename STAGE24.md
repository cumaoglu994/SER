# Aşama 24 · Dört duyguda çoklu çekirdek öğrenmesi

## Bulgular

**Aşama 24'ün iç seçimli ana sonucu 1.434 / 1.735 doğru, %82,65 doğruluk, 0,8263 makro F1 ve %82,57 UAR oldu.** Aşama 22'ye göre 26 hata düzeldi ve 35 yeni hata oluştu. Doğru sayısı üzgünde beş arttı, sakinde dokuz ve kızgında beş azaldı. Mutluda toplam değişmedi. Ana deney %85 eşiğinin 41 doğru gerisinde kaldı.

| Yöntem | Doğru | Doğruluk | Makro F1 |
|---|---:|---:|---:|
| Aşama 22 iç seçimli | 1.443 | %83,17 | 0,8317 |
| Eşit ağırlıklı çoklu çekirdek | 1.445 | %83,29 | 0,8328 |
| Yalnız testte alternatif sesle ortalama | 1.445 | %83,29 | 0,8324 |
| Yalnız testte hız ve diğer dönüşümler | 1.438 | %82,88 | 0,8291 |
| Testte her iki dönüşüm grubu | 1.450 | %83,57 | 0,8358 |
| Eğitim ve testte iki sürüm | 1.440 | %83,00 | 0,8299 |
| Yalnız alternatif ses | 1.429 | %82,36 | 0,8228 |
| Çekirdek hizalaması | 1.430 | %82,42 | 0,8239 |
| Bayes optimizasyonu, uzmanlar kapalı | 1.440 | %83,00 | 0,8299 |
| Yalnız sakin–üzgün uzmanı zorunlu | 1.434 | %82,65 | 0,8268 |
| Yalnız mutlu–kızgın uzmanı zorunlu | 1.436 | %82,77 | 0,8275 |
| İki uzman da zorunlu | 1.430 | %82,42 | 0,8245 |
| İç seçimli uzmanlar dahil | 1.434 | %82,65 | 0,8263 |

En yüksek sabit sonuç, temel ses, alternatif ses ve hız grubuna sırasıyla %30, %30 ve %40 ağırlık veren tta_both koşulunda görüldü. Aşama 22'ye kıyasla 26 düzeltme ve 19 yeni hata ile net yedi doğru kazanıldı. Üzgünde sekiz ek doğru, sakinde bir kayıp görüldü. Bu koşul %85'i geçmek için 25 ek doğruya ihtiyaç duyuyor. Dış sonuçlar incelenerek öne çıkarıldığı için bu değer keşif amaçlıdır.

| Konuşmacı | Kayıt | Aşama 22 | Sabit tta_both | Aşama 24 iç seçimli |
|---|---:|---:|---:|---:|
| 1157 | 150 | 146 | 147 | 146 |
| 1234 | 328 | 272 | 266 | 264 |
| 1358 | 328 | 265 | 275 | 268 |
| 1984 | 328 | 273 | 272 | 268 |
| 6783 | 328 | 278 | 280 | 280 |
| 7895 | 273 | 209 | 210 | 208 |

Sakin–üzgün uzmanı üç, mutlu–kızgın uzmanı iki dış turda iç seçimden geçti. Ana modelin 1.440 doğrusuna kıyasla uzmanlar toplam altı doğru kaybettirdi. Bu koşullarda uzmanları canlı modelde açmayı destekleyen bir sonuç bulunmadı.

### Ek deney

Sabit ağırlıklı eğitim korunarak her kodlayıcının test sürümlerine ayrı katsayılar verildi. Base için alternatif ses ve hız grubu, Large için alternatif ses, HuBERT için hız grubu, WavLM ve XLS-R için alternatif ses payları arandı. Her turda on başlangıç noktası ve 30 Bayes önerisiyle toplam 240 ek ayar sınandı. İç doğrulamada ilk sıradaki ayar 1.438 doğru (%82,88), ilk beş ayarın ortalaması 1.437 doğru (%82,82) verdi. [Ağırlıklar](tez_asama24/tta_weights.csv) · [Ek deney sonuçları](tez_asama24/tta.json)

Altı teknik test geçti. Doğrulama kodu ana aramanın Gauss süreci önerilerini, seçilen modellerin iç ve dış tahminlerini ve her iki aramanın kayıt bazlı sonuçlarını yeniden hesaplar. Canlı model değiştirilmedi.

## Değerlendirme

TurEV-DB'deki 1.735 benzersiz Türkçe kayıt ve altı konuşmacı korundu. Her dış turda bir kişinin tüm kayıtları test için ayrılır. O turda diğer beş konuşmacı sırayla iç doğrulama için ayrılır ve model kalan dört kişiyle eğitilir. Dış test için seçilen ayarlar beş eğitim konuşmacısının tamamıyla yeniden eğitilir. Testte her tahmin, yalnızca ilgili ses ve onun dönüşümleriyle üretilir. Etiketli veya etiketsiz ek kullanıcı kaydı gerekmez. Sınıflar mutlu, üzgün, sakin ve kızgındır.

Birincil ölçüt, birleştirilen dış tahminlerin doğruluğudur. %85'i geçmek için en az 1.475 doğru gerekir. [Aşama 22](STAGE22.md) iç seçimli referansı 1.443 doğrudur. Aynı altı konuşmacı önceki aşamalarda da incelendi. Testler keşifseldir ve başka bir derlemde doğrulama yerine geçmez.

## Çoklu çekirdek öğrenmesi

Kodlayıcı ağırlıkları sabittir. Her kodlayıcı için ayrı bir çekirdek kullanılır. Kayıt benzerliği, L2 normalizasyonundan sonraki kosinüs değeridir. Birden fazla katmanda kosinüslerin ortalaması alınır. Her çekirdek exp(−0,25 × (1 − benzerlik)) ile hesaplanır. Model bu beş çekirdeğin negatif olmayan, toplamı bir olan ağırlıklı birleşimiyle ridge sınıflandırması yapar. Aşama 22 önce benzerlikleri ortalayıp tek çekirdek oluşturduğu için aynı katsayılar iki yöntemde farklı sonuç verebilir.

- Eşit ağırlık kontrolünde her çekirdeğin katsayısı 0,20, ridge katsayısı 0,04'tür.
- Merkezlenmiş çekirdek hizalamasında yalnız eğitim kayıtlarından alınan benzerlikler ve sınıf eşleşmeleri kullanılır. Ağırlıklar, negatif olmayan düzenlileştirilmiş en küçük karelerle hesaplanır ve toplamları bire ölçeklenir.
- Bayes optimizasyonunda çekirdek ağırlıkları, ridge katsayısı ve ses sürümlerinin karışımı eğitim konuşmacıları arasındaki iç doğrulama ile belirlenir.

## Ses sürümleri ve test zamanı artırma

| Kodlayıcı | Temel sürüm | Alternatif | Hız ve diğer dönüşümler |
|---|---|---|---|
| Emotion2Vec+ Base | Sessizlik eklenmiş ve kırpılmamış özelliklerin ortalaması | Kırpılmamış | 0,90 ve 1,10 hız, kısa sessizlik, iki tekrar |
| Emotion2Vec+ Large | Temiz | Kırpılmamış | Temel sürüm |
| HuBERT | Temiz | Temel sürüm | 0,94 ve 1,06 hız, 30 dB gürültü |
| WavLM Large | Temiz | Kırpılmamış | Temel sürüm |
| XLS-R 300M | Temiz | Kırpılmamış | Temel sürüm |

WavLM ve XLS-R için özgün 44,1 kHz sesler 16 kHz'e çevrilir. Eşit uzunlukta işlemek için sağ tarafa bir sonraki 20 ms sınırına kadar sıfır eklenir. Her dosyanın özeti doğrulanır. Her konuşmacıdan bir örnek ayrıca tek başına kodlanıp toplu sonuçla karşılaştırılır. Yalnızca ikili benzerlikler önbelleğe kaydedilir. Diğer girdiler Aşama 8, 14 ve 22'den gelir.

Sadece testte artırma yapılan koşullarda eğitim aynı kalır. Aynı sesin farklı sürümlerindeki karar skorları ortalanır. tta_original temel ve alternatif sürümlere eşit ağırlık, tta_speed temel ve hız grubuna eşit ağırlık, tta_both temel ve alternatif sürümlere ayrı ayrı %30 ve hız grubuna %40 ağırlık verir. multiview eğitim ve testte iki sürüme de %50 ağırlık verir. original yalnız alternatif sütununu kullanır.

## Bayes optimizasyonu ve uzmanlar

Her dış tur için altı sabit koşul ve tek bir kodlayıcının öne çıktığı beş ek ayar başlangıç olarak kullanılır. Ardından Matérn 5/2 çekirdekli Gauss süreci ve beklenen iyileşme ölçütü, 4.096 Sobol noktasından 29 ek aday seçer. Toplam 40 deneme yapılır. Arama iç doğruluk eksi ortalama kare hatanın 0,1 katını modeller. Son seçimde önce iç doğru sayısı, eşitlikte düşük ortalama kare hata, sonra erken deneme tercih edilir. Ridge katsayısı logaritmik ölçekte 0,004–0,4 aralığındadır.

Arama tablosunda train_alt eğitimdeki alternatif payı, test_alt hız grubu hariç testteki alternatif payı, speed testteki hız grubunun toplam payıdır. Eğitimde alternatif payı sıfırdan büyükse hız grubu devre dışıdır. Eğitimde iki ses sürümü kullanılırsa bunların çekirdek uzayındaki ağırlıklı ortalamalarıyla çalışılır. Böylece bir kaydın türevleri bağımsız kayıt sayılmaz.

İki ikili uzman, yalnız kendi duygu çiftine ait eğitim kayıtlarıyla öğrenir. Ana modelin ilk iki skoru üzgün–sakin veya mutlu–kızgın ise ilgili uzman karar verebilir. İlgili kaydın gerçek etiketi yönlendirmede kullanılmaz. Her uzman için kapalı durum, ana aramanın seçtiği ayar, eşit ağırlıklı kontrol, iki sürümlü eğitim, alternatif ses ve hız artırması iç doğrulamada karşılaştırılır. Kazanç yoksa uzman kapalı kalır.

scores.csv dosyasında bo uzmanlardan önceki, selected iç seçimli uzmanlar dahil birincil sonuçtur. sad_calm_only ve happy_angry_only seçilen ana ayarla ilgili uzmanı her uygun kayıtta zorunlu çalıştırır. both_always ikisini de zorunlu çalıştırır. UAR, dört sınıfın duyarlılık ortalamasıdır. pair_errors önceki aşamalardaki gibi yalnız sakin–üzgün yönlerindeki toplam hatadır. Karışıklık matrislerinde satırlar gerçek, sütunlar tahmin edilen sınıftır.

## Tekrarlama

SER klasöründe önceki aşamaların yerel özellikleri, model ağırlıkları, TurEV-DB sesleri ve Python ortamı gerekir. İndirme yapılmaz.

```sh
sh run_stage24.sh
```

[Ölçütler](tez_asama24/scores.csv) · [Konuşmacılar](tez_asama24/speakers.csv) · [Arama geçmişi](tez_asama24/search.csv) · [Uzmanlar](tez_asama24/specialists.csv) · [Tahminler](tez_asama24/predictions.csv) · [Karışıklık matrisleri](tez_asama24/metrics.json)
