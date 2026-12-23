# Aşama 21 · CREMA-D ile Türkçe duygu tanıma deneyi

## Araştırma sorusu

İngilizce cümlelerle eğitimi desteklemek, modelin daha önce duymadığı Türkçe konuşmacılarda başarıyı artırıyor mu? Özellikle, ek veride sakin örneği bulunmadığında mevcut dört sınıfın her biri nasıl etkileniyor?

## Bulgular

| Test | Sınıflandırıcının eğitim verisi | Doğru | Doğruluk | Makro F1 |
|---|---|---:|---:|---:|
| Türkçe, 4 duygu | TurEV-DB | 1.404 / 1.735 | %80,92 | 0,8074 |
| Türkçe, 4 duygu | TurEV-DB ve CREMA-D | 1.402 / 1.735 | %80,81 | 0,8043 |
| Türkçe, 3 duygu | TurEV-DB | 1.195 / 1.327 | %90,05 | 0,8977 |
| Türkçe, 3 duygu | TurEV-DB ve CREMA-D | 1.195 / 1.327 | %90,05 | 0,8978 |
| Türkçe, 3 duygu | CREMA-D | 1.119 / 1.327 | %84,33 | 0,8408 |
| İngilizce, 3 duygu | TurEV-DB | 776 / 819 | %94,75 | 0,9472 |
| İngilizce, 3 duygu | CREMA-D | 791 / 819 | %96,58 | 0,9658 |

Dört duygu testinde birleşik eğitim 22 hatayı düzeltti ve 24 yeni hataya yol açtı. Üç konuşmacıda doğru sayısı arttı, diğer üçünde azaldı. Doğru sayısındaki değişim mutluda +9, üzgünde +6, kızgında −3 ve sakinde −14 oldu. Bu pilot canlı modeli değiştirmeyi desteklemiyor. Sakin çıkarılınca hem sınıf sayısı hem test kümesi değiştiği için %90,05 dört sınıflı sistemin yeni başarı oranı olarak yorumlanamaz.

| Şiddet | Kayıt | Dinleyici oylarında hedef tek başına birinci | Türkçe eğitimle doğru | İngilizce eğitimle doğru |
|---|---:|---:|---:|---:|
| Düşük | 273 | 50 | 258 | 262 |
| Orta | 273 | 96 | 258 | 266 |
| Yüksek | 273 | 142 | 260 | 263 |

Dinleyicilerin hedef duyguya katılımı şiddetle artarken Türkçe eğitimli sınıflandırıcının doğru sayısı yalnızca iki kayıt değişti. İngilizce sonuçlar, oyuncunun hedeflediği duyguyu tek bir cümlede ayırt etme başarısıdır. Algılanan duyguya ilişkin bağımsız bir doğrulama sağlamaz.

## Verinin kaynağı ve denetimi

[CREMA-D, Cao ve arkadaşları (2014)](https://doi.org/10.1109/TAFFC.2014.2336244) verisinin ses arşivi [Hugging Face kopyasından](https://huggingface.co/datasets/myleslinder/crema-d/tree/8a11ae8cb89df0d49a85ab0a64410a9f354c11e4/data) indirildi. Oylar, lisans ve dosya listesi [resmî GitHub deposundan](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) alındı. Veri tabanı ODbL 1.0, içerikler DbCL 1.0 kapsamındadır. Yerel kopyada README.md ve LICENSE.txt bulunur. Depo sahipleri gönüllü bir kullanım formu rica ediyor. Form gönderilmedi.

Her WAV dosyasının boyutu ve SHA-256 değeri kullanılarak Git LFS işaretçisi yeniden oluşturuldu ve resmî dizindeki Git nesne kimliğiyle karşılaştırıldı. Arşivde 1040_ITH_SAD_X olarak adlandırılmış kayıt, içerik eşleşmesi doğrulanarak 1040_ITH_SAD_XX adıyla kaydedildi. 7.442 dosyanın tamamı doğrulandı. Video indirilmedi.

Aynı ses verisini taşıyan üç çift farklı hedef etiketlere sahipti. 1006_TIE mutlu/nötr, 1013_WSI iğrenme/üzgün ve 1017_IWW kızgın/korku çiftlerinin iki tarafı da seçim dışında bırakıldı. 1076_MTI_SAD_XX kaydında sinyal değişimi yoktu. Bu yedi kayıt pilot cümlesine ait değildi.

## Deney düzeni

- CREMA-D içinden 91 oyuncunun “It's eleven o'clock” (IEO) cümlesini mutlu, üzgün ve kızgın seslendirdiği düşük, orta ve yüksek şiddetli kayıtlar seçildi. Oyuncu başına dokuz, duygu başına 273, toplam 819 kayıt kullanıldı. Seçim dinleyicilerin oylarından bağımsız yapıldı. Modelin girişine şiddet etiketi verilmedi.
- Ana karşılaştırma dört sınıflı [TurEV-DB](https://aclanthology.org/2020.sltu-1.52/) testidir. Her turda bir Türkçe konuşmacının tüm sözcükleri dışarıda tutuldu. Kontrol yalnızca kalan beş konuşmacıyla, birleşik model aynı beş konuşmacı ve 819 İngilizce kayıtla eğitildi. Tüm Türkçe test tahminleri birleştirildi. Kontrol sonuçları Aşama 14 sabit 0,5 tahminleriyle kayıt bazında karşılaştırıldı.
- Üç sınıflı ek deneyde sakin eğitimden ve testten çıkarıldı. CREMA-D nötr kayıtları hiçbir deneyde sakin sayılmadı. İki yönlü doğrudan aktarımda sınıflandırıcı sadece kaynak derleme üzerinde eğitildi. İngilizce kontrol her turda bir oyuncunun dokuz kaydını birlikte dışarıda tuttu.
- Aşama 20'deki sabit Emotion2Vec+ Base ve HuBERT temsilleri eşit ağırlıkla birleştirildi. Gama ve ridge katsayısı 0,25 olarak korundu. Yalnızca sınıflandırıcı yeniden eğitildi. RAVDESS ve sentetik sesler eklenmedi.
- Hedef, oyuncunun canlandırması istenen duygudur. Ses dinleyenlerin oylarında hedef duygu tek başına en yüksek oyu aldıysa eşleşme sayıldı. Oy eşitlikleri eşleşme sayılmadı. Dinleyicilerin altı, modelin üç seçeneği olduğundan oranlar doğrudan insan ve model başarısı olarak karşılaştırılamaz.

Bu deney tek bir İngilizce cümleyle sınırlıdır. Dil, kayıt koşulu ve konuşmacı çeşitliliği birlikte değişir. Gözlenen fark yalnızca konuşmacı sayısına bağlanamaz. Ön eğitimli kodlayıcıların bu kayıtları daha önce görmediği doğrulanmadı. Türkçe hedef yine tek sözcüklerdir.

## Dosyalar ve yeniden çalıştırma

SER klasöründe yerel Aşama 17 ortamı ve önbelleğe alınmış kodlayıcılar gerekir.

```sh
sh download_stage21.sh
.venv/bin/python stage21_data.py
.venv/bin/python stage21.py
.venv/bin/python verify_stage21.py
```

Ses kayıtları ve oyuncu bazında IEO özellikleri runs/stage21 altında tutulur. Kodlayıcı veya ön işleme değiştirilirse yeni bir özellik önbelleği kullanılmalıdır.

[Ölçütler ve karışıklık matrisleri](tez_asama21/metrics.json) · [Konuşmacılar](tez_asama21/speakers.csv) · [Türkçe tahminler](tez_asama21/turev.csv) · [İngilizce tahminler](tez_asama21/cremad.csv) · [Şiddet düzeyleri](tez_asama21/intensity.csv)

Matrislerde satırlar hedef, sütunlar tahmindir. Sıralama her deneyin labels alanındadır. Türkçe tahmin dosyasında sakin kayıtların üç sınıflı sonuç hücreleri boş bırakılmıştır.
