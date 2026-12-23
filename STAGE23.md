# Aşama 23 · Dört duyguda konuşmacı bağımsız tanıma

## Amaç ve karşılaştırma

Aynı konuşmacıdan ek kayıt veya etiket almadan yeni bir Türkçe konuşmacının tek sözcüğünü mutlu, üzgün, sakin veya kızgın olarak sınıflandırmak hedeflendi. TurEV-DB'nin 1.735 kaydı ve altı konuşmacısı korundu. %85'i aşmak için en az 1.475 doğru gerekir. [Aşama 22](STAGE22.md) iç seçimli sonucu 1.443 doğru (%83,17) ile karşılaştırma noktasıdır. Aşama 22'deki eşit ağırlıklı sabit modelin 1.445 doğrusu ayrı bir kontroldür.

## Bulgular

**İç doğrulamayla seçilen Aşama 23 modeli 1.438 doğru tahminle %82,88 doğruluk, 0,8288 makro F1 ve %82,75 UAR elde etti.** %85'i geçmek için 37 ek doğru gerekirdi. Aşama 22'nin iç seçimli tahminleriyle karşılaştırıldığında 10 hata düzeldi ve 15 yeni hata oluştu. Doğru sayısı mutluda ve sakinde dörder azaldı, üzgünde iki, kızgında bir arttı. Sakin ve üzgün arasındaki hatalar 104'ten 111'e yükseldi.

| Yöntem | Doğru / 1.735 | Doğruluk | Makro F1 |
|---|---:|---:|---:|
| Aşama 22 iç seçimli | 1.443 | %83,17 | 0,8317 |
| Aşama 22 sabit beşli ridge | 1.445 | %83,29 | 0,8329 |
| Eşit ağırlıklı sinir ağı | 1.289 | %74,29 | 0,7370 |
| Öğrenilebilir dikkat | 1.294 | %74,58 | 0,7397 |
| Dikkat ve karşıt öğrenme | 1.306 | %75,27 | 0,7474 |
| Dikkat ve uzman karışımı | 1.301 | %74,99 | 0,7455 |
| LoRA kapalı kontrol | 1.299 | %74,87 | 0,7451 |
| LoRA açık | 1.314 | %75,73 | 0,7543 |
| Dört yöntemin birlikte eğitimi | 1.306 | %75,27 | 0,7488 |
| Sınıfa özgü yönlendirme | 1.356 | %78,16 | 0,7805 |
| Aşama 23 iç seçimli birleşim | 1.438 | %82,88 | 0,8288 |

Dikkat modeli eşit ağırlıklı sinir ağına göre beş ek doğru tahmin sağladı. Dikkat modeline karşıt kayıp eklendiğinde 12, uzman karışımı eklendiğinde yedi ek doğru elde edildi. LoRA'nın kendi dondurulmuş kontrolüne göre kazancı 15 kayıttı. Bu farkların hiçbiri önceki beşli ridge modelini geçmeye yetmedi.

### Konuşmacılara göre iç seçim

| Test konuşmacısı | Kayıt | Seçilen karışım | Aşama 22 doğru | Aşama 23 doğru |
|---|---:|---|---:|---:|
| 1157 | 150 | Yalnız ridge | 146 | 146 |
| 1234 | 328 | %85 ridge, %15 LoRA | 272 | 270 |
| 1358 | 328 | %85 ridge, %15 karşıt öğrenme | 265 | 262 |
| 1984 | 328 | %85 ridge, %15 birleşik sinir ağı | 273 | 272 |
| 6783 | 328 | Yalnız ridge | 278 | 280 |
| 7895 | 273 | %85 ridge, %15 dikkat | 209 | 208 |

Dört turda sinir ağlarına yalnız %15 ağırlık verildi, iki turda yalnız sabit ridge modeli seçildi. Aşama 22'ye göre doğru sayısı bir konuşmacıda arttı, birinde aynı kaldı ve dördünde azaldı. Bu nedenle ana karşılaştırma sonucu olarak Aşama 22 korunmalıdır.

Yedi teknik test geçti. Ayrı doğrulama betiği 21 eğitim ayrımında yedi yöntemin iki başlangıcını, 33 adayın iç seçimini ve dış tahminlerden hesaplanan ölçütleri kontrol etti. Test konuşmacısının etiketleri değiştirilerek yapılan kontrollerde o konuşmacının değerlendirme için üretilen tahminleri aynı kaldı.

## Modeller

Kayıtlar Emotion2Vec+ Base, Emotion2Vec+ Large, HuBERT, WavLM Large ve XLS-R 300M ile temsil edildi. Base için sessizlik eklenmiş ve orijinal sesin birleştirilmiş özellikleri, Large için temiz ve orijinal sesin ortalama ve standart sapma vektörlerinin ortalaması kullanıldı. Diğer üç kodlayıcı için Aşama 22'deki katman vektörleri birim uzunluğa getirilip ortalandı. Her dalın girdileri yalnız eğitim kayıtlarının sütun istatistikleriyle standartlaştırıldı ve ±5'te sınırlandı.

| Kod | Yöntem | Deneyin ölçtüğü fark |
|---|---|---|
| equal | Eşit ağırlıklı sinir ağı | Beş dal için aynı katsayı |
| attention | Dikkatle birleştirme | Kayda göre öğrenilen beş dal ağırlığı |
| contrast | Denetimli karşıt öğrenme | Dikkat modeline farklı konuşmacılar arasında karşıt kayıp eklenmesi |
| moe | Uzman karışımı | Dikkat modeli üzerinde dört uzman ve öğrenilen yönlendirici |
| frozen | Dondurulmuş kontrol | WavLM ve XLS-R'nin son bloklarından iki ek dal, LoRA güncellemesi kapalı |
| lora | Düşük dereceli uyarlama | Aynı iki dalda öğrenilen LoRA matrisleri |
| combined | Birleşik model | Dikkat, karşıt öğrenme, uzman karışımı ve LoRA birlikte |

Her dalda 64 boyutlu doğrusal izdüşüm, katman normalizasyonu ve GELU kullanıldı. Dikkat ağı, dal puanlarını 32 birimli ara katmandan geçirip softmax ile normalize eder. Karşıt öğrenmede aynı duyguyu ifade eden farklı konuşmacılar pozitif çifttir. Aynı konuşmacıya ait çiftler karşıt kayba girmez. Sıcaklık 0,15 ve kayıp ağırlığı 0,15'tir. Uzmanların her biri dört sınıf skoru üretir. Her uzman ayrıca bir duygunun diğerlerinden ayrılması için eğitilir. Dört uzmanın skorları kayda özgü yönlendirme olasılıklarıyla ağırlıklandırılıp ana skorlara eklenir. Yönlendirici kaybının katsayısı 0,20, uzmanların ek kaybının katsayısı 0,25'tir.

### LoRA kapsamı

WavLM Large ve XLS-R 300M'nin son Transformer bloğundaki ileri beslemeli ağın çıkış izdüşümünde derece 8, alfa 16 kullanıldı. Her kodlayıcının özgün parametreleri donduruldu. Ek dalların girdisi son normalizasyondan önceki blok çıktısının zaman ortalamasıdır. Böylece doğrusal düzeltme zaman ortalamasından sonra da hesaplanabilir. Her eğitim bölümünde giriş ve çıkış için ortalama vektör çıkarılır, her tensör tek bir ölçekle bölünür. Bu, LoRA katsayısının girdinin ve çıktının ölçeklerine göre yeniden ifade edilmesine karşılık gelir. Standartlaştırılmış çıkışa 2 × B(A(x)) eklenir. İki kodlayıcıda toplam 81.920 LoRA parametresi öğrenilir.

Her kodlayıcı için altı ses üzerinde, normalizasyon öncesinde sıfırdan farklı örnek LoRA matrisleri doğrudan katmana uygulanarak önbellekle karşılaştırıldı. En yüksek göreli fark WavLM'de 0,000034 ve XLS-R'de 0,000006 altındaydı. Zaman ortalaması öncesi ve sonrası türevlerin eşitliği küçük bir sayısal testte de kontrol edildi. Bu deney yalnız son izdüşümü uyarlar. Dikkat katmanları ve diğer kodlayıcı ağırlıkları güncellenmez.

## Eğitim ve seçim

Her dış turda bir konuşmacı tüm kayıtlarıyla testte tutulur. Kalan beş kişinin her biri iç doğrulama için sırayla ayrılır. Dört kişilik eğitim kümeleri dış ve iç konuşmacıların yeri değişince aynı kaldığından 15 benzersiz iç eğitim kümesi yeterlidir. Altı dış eğitimle birlikte 21 ayrım, yedi model ve iki tohum (23, 73) toplam 294 eğitim oluşturur. Her model 14 dönem, 128 kayıtlık gruplar, AdamW, 0,0015 başlangıç öğrenme oranı, 0,03 ağırlık azaltma, kosinüs çizelgesi ve 0,05 etiket yumuşatmayla eğitilir. İki başlangıcın olasılıkları ortalanır.

Ana deneyin iç doğrulamasında Aşama 22 sabit beşli ridge kontrolü, yedi sinir ağı ve beş yeni yöntemin olasılık ortalaması kullanılır. Bu beş yöntem attention, contrast, moe, lora ve combined'dır. Ridge karar değerlerine 5 çarpanı ve softmax uygulanır. Her ağ veya ortalama için %15, %35, %60 ve %100 ağ payı karşılaştırılır. Yalnız ridge dahil 33 aday vardır. En fazla doğru, eşitlikte en küçük ortalama kare hata ve ardından alfabetik ad seçimi kullanılır. Dış turda yalnızca iç doğrulamada seçilen ayar ana sonuca girer.

Ek deneyde her sınıf için ayrı ağırlık üreten bir yönlendirici sınanır. Girdi olarak Aşama 22'deki farklı ses temsillerinin ve Aşama 23'teki yedi ağın skorlarını kullanır. Yönlendiricinin eğitiminde her satırın skorunu üreten model hem o satırın konuşmacısını hem dış test konuşmacısını eğitim dışında bırakır. Sınıfa göre ağırlıklar, modelin kayıt üzerindeki güven skoruna da bağlıdır. Doğrusal bir düzeltme terimi ayrıca öğrenilir. Bu ek deney ana seçim havuzuna dahil edilmez.

## Sınırlar

Sonuçlar altı konuşmacı ve izole Türkçe sözcüklerle sınırlıdır. Aynı kişiler daha önceki aşamalarda da değerlendirilmiştir ve ön eğitim verileriyle örtüşmeler bilinmemektedir. Farklar bağımsız bir dış doğrulama veya istatistiksel üstünlük kanıtı sayılmamalıdır. Dört duygunun tamamı testte tutuldu. Her kayıt bir kez dış test tahmini aldı. Bu çalışmada canlı uygulama güncellenmedi.

## Tekrarlama

SER dizinindeki yerel Python ortamı, temiz TurEV-DB kayıtları, Aşama 14 ve 22 özellikleri, Aşama 22'nin üç deneyine ait iç ve dış skorlar ve iki yerel model gerekir.

```sh
sh run_stage23.sh
```

Koşu, runs/stage23 dizinindeki tamamlanmış ayrımları tekrar kullanır. Yeni deneyde model veya eğitim kodu değişirse bu önbellek başka bir adla korunmalı ve yeni bir dizinde eğitim yapılmalıdır. Eğitim sonunda yeniden değerlendirilebilen kat skorları saklanır. Ayrı bir canlı kullanım modeli üretilmez.

[Sonuçlar](tez_asama23/scores.csv) · [Konuşmacılar](tez_asama23/speakers.csv) · [İç doğrulama](tez_asama23/inner.csv) · [Tahminler](tez_asama23/predictions.csv) · [Dikkat ağırlıkları](tez_asama23/attention.csv) · [Sınıfa göre ağırlıklar](tez_asama23/gate_weights.csv) · [Karışıklık matrisleri](tez_asama23/metrics.json)
