# Türkçe konuşmada duygu tanıma • 10 haftalık tez planı

**Önerilen başlık** — Türkçe Konuşmada Duygu Tanıma için Akustik ve Metinsel Temsillerin Birleştirilmesi ve Konuşmacı Bağımsız Değerlendirme

**Araştırma sorusu** — Aynı sözcüklerin farklı tonlarda tekrarlandığı bir veri setinde, ön eğitimli ses temsilleri ve otomatik metin dökümleri, openSMILE özelliklerine hangi koşullarda katkı sağlar? Bu katkı yeni konuşmacılarda korunur mu?

## Başlangıç noktası

Seminerin 5. bölümündeki hipotezleri deneylerle sınayacağız. Bildirinin Tablo IV’ünde 347 kayıtlık testte openSMILE + HistGradientBoosting %91,07 (316 doğru), çok modlu model %89,34 (310 doğru), MLP %88,76 (308 doğru) elde etmiş. Aynı 347 örnekte %93 için 323 doğru gerekir. Yedi ek doğru tahmin hedefi farkın ölçeğini gösterir. Eski test model seçiminde görüldüğünden bağımsız nihai değerlendirme için kullanılmamalı.

### Yerel pilot

SER dizininde NumPy, pandas ve scikit-learn kurulu ortamda `python3 tez_pilot.py` çalıştırılır. Dört hazır CSV'deki 1.735 ad ve etiket orijinal WAV dosyalarıyla eşleşti. 1.582 sayısal özellik kullanıldı. id, name, class ve emotion girdilerden çıkarıldı. Ölçekleyici her turda yalnızca eğitim verisine uyarlandı. Sabit RBF-SVM, C=10 ve dengeli sınıf ağırlıkları kullanıldı. Model ağırlıkları kaydedilmedi.

| Protokol | Doğruluk | Macro F1 |
|---|---:|---:|
| Sınıf oranları korunarak 5 katlı kayıt bazlı doğrulama, tohum 42 | %88,18 | 0,8791 |
| Her turda bir konuşmacı dışarıda, 6 tur, birleştirilmiş tahminler | %42,77 | 0,4289 |

Dosya adı başındaki sayı konuşmacı kimliği kabul edildi. Kaynak veri açıklamasıyla teyit et. Konuşmacı bazında 1157 %44,00, 1234 %50,61, 1358 %21,34, 1984 %55,49, 6783 %46,34, 7895 %38,83. 1157 yalnızca kızgın ve üzgün sınıflarını içeriyor. 7895 için mutlu sınıfı 29 örnek. Bu yüzden sınıf destek sayılarını raporla. Dört sınıflı Macro F1'i tüm dış kat tahminlerini birleştirerek hesapla. Eski bildirinin veri bölümü bilinmediği için pilotla doğrudan üstünlük kıyaslaması yapma.

## Deney kuralları

1. **Kayıt bazlı hedef** — Aynı dış katlarda yeniden eğitilmiş HistGradientBoosting’i geçmek ve %93 doğruluğu denemek. Beş dış kat, eğitim tarafında üç iç kat kullan. Eski 347 kayıt kimliği bulunursa ayrı tarihsel karşılaştırma yap.
2. **Yeni konuşmacı hedefi** — Altı dış turda birer konuşmacıyı ayır. Kalan beş kişi üzerinde iç doğrulamada konuşmacıları ayrı tut. Birincil ölçüt birleştirilmiş Macro F1, ikincil ölçütler doğruluk, sınıf duyarlılıklarının ortalaması ve kişi başına doğruluk. Aynı protokolde en güçlü tek ses modeline göre farkı göster.
3. **Seçim** — Deney listesini önceden sabitle. Özellik seçimi, normalizasyon, erken durdurma, eşik ve füzyon ağırlıkları yalnızca iç eğitim ve doğrulamada belirlensin. Dış katlara bakarak ayar değiştirme. Pilot sonuçlarının keşif amaçlı olduğunu yaz. Bağımsız doğrulama için mümkünse daha önce görülmemiş ikinci veri kullan.
4. **Kayıt** — Her çalıştırmada veri sürümü, dosya kimlikleri, kat, tohum, model sürümü, ayarlar, süre, bellek, gerçek etiket ve sınıf olasılıklarını sakla. Sinir ağlarında 3 sabit tohum kullan. Aynı örneklerde doğruya ve yanlışa dönen tahminleri say. Altı konuşmacıdan kaynaklanan belirsizliği açıkla.

## Uygulama takvimi

| Hafta | Yapılacak iş | Hafta sonu çıktısı |
|---|---|---|
| 1 | Yalnızca Sound Source altından yeni bir dizine ön işleme yap. 2.433 satırlık eski tabloyu koru. 698 fazla satırı dışarıda bırak. Dosya adına gömülü duygu kodunu girdiye verme. Ses içeriklerini ve etiketleri kontrol et. | 1.735 benzersiz satır, konuşmacı ve sözcük kimlikleri, sabit kat listeleri |
| 2 | Bildirinin özgün kodunu ve katlarını ara. Mevcut betikteki 20 dB ve tepe normalizasyonu ile bildirinin 40 dB ve RMS ayarını ayır. Hazır CSV özelliklerini yeniden işlenmiş WAV'lardan çıkarılmış gibi tanımlama. | Yöntem tablosu, tekrar üretim sınırları, giriş ve veri bölümü |
| 3 | SVM, HistGradientBoosting ve MLP’yi iki protokolde karşılaştır. HistGradientBoosting için yaprak sayısı 7/15, öğrenme oranı 0,05/0,1 ve L2 0/1 dene. İç katlarda seç. | Temel modeller tablosu ve hata matrisi |
| 4 | Wav2Vec 2.0 ve erişilebilirse HuBERT-TR ile dondurulmuş ses temsilleri çıkar. Zaman boyunca ortalama ve standart sapmayı küçük bir sınıflandırıcıya ver. | Ses kodlayıcı karşılaştırması ve eğitim maliyeti |
| 5 | En iyi ses kodlayıcısını openSMILE ile birleştir. Önce doğrulamada seçilen ağırlıklı olasılık ortalamasını, sonra öğrenilebilir kapıyı dene. LoRA için r=8, alfa=16 ile başla. | Akustik birleşimin tek modellere katkısı |
| 6 | Temiz seslerden Whisper dökümlerini yeniden üret. Sözcüklerle Türkçe yazım farklarını gözeterek kontrol et. BERTurk tek başına, ses + BERTurk ve ses + openSMILE + BERTurk deneylerini yap. | Metin hataları, metnin katkısı ve mimari çizimi |
| 7 | Aynı ses omurgasında basit birleştirme ile çapraz dikkati karşılaştır. Metin sorgu, sesin zaman adımları anahtar ve değer olsun. LoRA açık/kapalı ve veri artırmalı/artırmasız kontrol yap. | Bileşen katkı tablosu ve yöntem bölümü |
| 8 | Temiz, 20, 10 ve 5 dB sinyal-gürültü oranlarında sabit gürültüyle değerlendir. Gürültülü sesten metni yeniden üret. ITUDB erişimi varsa etiketleri önceden eşleştir ve ortak sınıfları ayrı raporla. | Dayanıklılık eğrisi, varsa ikinci veri seti sonuçları |
| 9 | Sakin–üzgün ve mutlu–kızgın hatalarını, performansı düşük konuşmacıları ve ASR hatalarını incele. Sözcükleri gruplandırarak görülmemiş kelime testi ekle. | Bulgular, tartışma ve sınırlılıklar |
| 10 | Tablo ve şekilleri kayıtlı tahminlerden yeniden üret. Kaynakça, etik beyan, üniversite şablonu ve danışman düzeltmelerini tamamla. | Tez PDF’i, yeniden çalıştırma yönergesi, savunma sunumu |

## Karar noktaları

- 3. haftada kayıt bazlı sonuç çok yüksekse önce kopya, etiket sütunu ve dosya adından bilgi sızıntısını araştır.
- 5. haftada akustik birleşim iyileşmiyorsa modellerin aynı örneklerde hata yapıp yapmadığını kontrol et. Ek karmaşıklığın maliyetini raporla.
- 6. haftada metin katkısı düşükse gerçek sözcük ile ASR dökümünü ayrı deneylerde karşılaştır. Gerçek sözcük yalnızca kontrollü analiz içindir. Tek sözcüklerden doğal konuşma hakkında geniş sonuç çıkarma.
- Süre kısıtlıysa ikinci kodlayıcı ve ikinci veri setini ertele. Konuşmacı bağımsız değerlendirmeyi, metin çıkarma deneyini ve temel modelleri koru. Yapılmayan deneyleri gelecek çalışma olarak belirt.

## Tezin yazım sırası

1. Girişte araştırma sorularını ve ölçülebilir hedefleri ver.
2. Literatür tablosunda veri seti, konuşmacı sayısı, bölme yöntemi ve ölçütü yan yana göster.
3. Kuramsal bölümde kullanılan mimarilere odaklan. Kullanılmayanları literatürde tut.
4. Yöntemde ön işleme, veri ayrımı, mimari, model seçimi ve hesaplama bütçesini açıkla.
5. Seminerdeki beklenen bulguları gerçek deney tablolarıyla değiştir. Bildiriden alınan sonuçları atıfla ayır.
6. Tartışmada hangi bileşenin hangi koşulda yararlı olduğunu ve yeni konuşmacılara aktarım sınırlarını açıkla. Sonuçta araştırma sorularını tek tek yanıtla.
