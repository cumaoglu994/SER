# Aşama 20 · RAVDESS ve TurEV-DB ile diller arası duygu tanıma

## Araştırma sorusu

Türkçe tek sözcüklerle eğitilen sınıflandırıcıya İngilizce cümleler eklemek, eğitimde hiç yer almayan Türkçe konuşmacıların kayıtlarında doğruluğu ve makro F1 değerini değiştiriyor mu?

## Sonuçlar

| Test | Sınıflandırıcının eğitimi | Doğru | Doğruluk | Makro F1 |
|---|---|---:|---:|---:|
| Türkçe | TurEV-DB | 1.404 / 1.735 | %80,92 | 0,8074 |
| Türkçe | TurEV-DB ve RAVDESS | 1.404 / 1.735 | %80,92 | 0,8068 |
| Türkçe | RAVDESS | 1.290 / 1.735 | %74,35 | 0,7361 |
| İngilizce | RAVDESS | 715 / 767 | %93,22 | 0,9323 |
| İngilizce | RAVDESS ve TurEV-DB | 715 / 767 | %93,22 | 0,9322 |
| İngilizce | TurEV-DB | 716 / 767 | %93,35 | 0,9334 |

Türkçe testte birleşik eğitim 18 hatayı düzeltti ve daha önce doğru sınıflanan 18 kaydı yanlış sınıfladı. Bir konuşmacıda dört ek doğru tahmin elde edildi. Üç konuşmacıda doğru sayısı toplam dört azaldı ve ikisinde aynı kaldı. Sabit kontrol modeliyle karşılaştırıldığında Türkçe doğruluk artmadı, makro F1 çok az düştü. Bu deney canlı modeli değiştirmeyi desteklemiyor.

İngilizce testte Türkçe sınıflandırıcı kontrol modelinden yalnızca bir fazla doğru tahmin yaptı. Aktarım burada sınıflandırıcının eğitim verisini ifade eder. Ön eğitimli kodlayıcıların bu derlemleri daha önce görmediği doğrulanmadı. Sonuçlar doğal konuşmada veya başka dillerde aynı başarının elde edileceğini göstermez.

## Veri ve kaynaklar

[TurEV-DB](https://aclanthology.org/2020.sltu-1.52/) tarafında daha önce temizlenen 1.735 kayıt ve altı konuşmacı kullanılır. İngilizce kaynak Steven R. Livingstone ve Frank A. Russo (2018), [RAVDESS](https://doi.org/10.5281/zenodo.1188976), [yayın](https://doi.org/10.1371/journal.pone.0196391). Zenodo kaydındaki lisans [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Sesler yerel deneyde işlenir. Tez sonuç dizininde ses dosyaları bulunmaz.

RAVDESS konuşma arşivindeki 1.440 WAV dosyasından dört ortak duygu seçilir. Kod 02 sakin, 03 mutlu, 04 üzgün, 05 kızgındır. Nötr, korku, şaşkınlık ve iğrenme kapsam dışıdır. 24 oyuncunun her biri dört duyguyu iki şiddette, iki cümleyle ve iki tekrarla seslendirir. Böylece duygu başına 192, oyuncu başına 32 ve toplam 768 aday kayıt vardır. 7. oyuncunun normal şiddette ikinci cümleyi mutlu seslendirdiği iki tekrarın çözümlenmiş ses örnekleri aynıdır. [Kopya tespitinde](tez_asama20/duplicates.csv) ilk tekrar tutulur. Analiz 191 mutlu, 192 üzgün, 192 sakin ve 192 kızgın olmak üzere 767 benzersiz kayıt içerir. Kayıt etiketleri oyuncudan istenen duyguyu belirtir.

## Değerlendirme

Aşama 17 ile aynı sabit temsil kullanılır. Emotion2Vec+ Base için sessizlik eklenmiş ve orijinal sesin temsilleri ortalanır. HuBERT için temizlenmiş sesten 2, 4, 6, 9 ve 12. katman özetleri alınır. İki kodlayıcının ağırlıkları eşittir. Kodlayıcılar dondurulur. Yalnızca çekirdek ridge sınıflandırıcısı yeniden eğitilir. Gama ve düzenlileştirme katsayısı 0,25 olarak sabittir. Sentetik kayıtlar kullanılmaz.

| Deney | Türkçe testte eğitim | İngilizce testte eğitim |
|---|---|---|
| Doğrudan aktarım (transfer) | Yalnızca RAVDESS | Yalnızca TurEV-DB |
| Kontrol (baseline) | Kalan 5 Türkçe konuşmacı | Kalan 23 İngilizce konuşmacı |
| Birleşik (mixed) | Kalan 5 Türkçe konuşmacı ve tüm RAVDESS | Kalan 23 İngilizce konuşmacı ve tüm TurEV-DB |

Kontrol ve birleşik deneylerinde bir konuşmacının tüm duygu, cümle ve tekrarları birlikte testte tutulur. Her kayıt her koşulda bir kez tahmin edilir. Ölçütler birleştirilmiş test tahminlerinden hesaplanır. UAR sınıf duyarlılıklarının aritmetik ortalamasıdır. Karışıklık matrislerinin satırları hedef, sütunları tahmindir. Sıra mutlu, üzgün, sakin, kızgındır.

Türkçe kontrol Aşama 14 sabit 0,5 sütunuyla karşılaştırılır. Tezdeki %80,58 iç seçimli deney farklıdır. İki derlem arasında dil, kayıt ortamı, konuşma süresi, oyuncular ve içerik birlikte değişir. Sonuçlar tek başına dil etkisini ölçmez. İngilizce kayıtlar sadece iki farklı cümle içerdiğinden görülmemiş cümlelere genelleme sınanmaz. Türkçe test tek sözcüklerle sınırlıdır.

## Tekrar çalıştırma

SER klasöründe Aşama 17 ortamı ve yerel kodlayıcılar kullanılır. Arşiv yoksa aşağıdaki komut indirir.

```sh
mkdir -p runs/stage20
file=runs/stage20/Audio_Speech_Actors_01-24.zip
test -f "$file" || curl -fL --retry 3 'https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1' -o "$file"
.venv/bin/python stage20.py
.venv/bin/python verify_stage20.py
```

Kod Zenodo MD5 değerini ve ZIP içeriğinin CRC değerlerini kontrol eder. Özellikler runs/stage20 altında oyuncu başına bir NPZ dosyasında saklanır. Kodlayıcı veya ön işleme değişirse yeni bir önbellek dizini kullanın.

[Ölçütler](tez_asama20/metrics.json) · [Konuşmacılar](tez_asama20/speakers.csv) · [Türkçe tahminler](tez_asama20/turev.csv) · [İngilizce tahminler](tez_asama20/ravdess.csv)
