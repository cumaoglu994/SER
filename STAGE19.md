# Aşama 19 · Türkçe cümlelerle aktarım deneyi

## Veri tercihi

[TurES makalesinin](https://link.springer.com/article/10.1186/1687-4722-2013-26) son notunda verilen www.turesdatabase.com ile ana alan adı bu denemede DNS üzerinden çözümlenemedi. Kamuya açık doğrulanmış ikinci bir indirme adresi bulunamadı. Bu durum kalıcı kapanma kanıtı değildir.

[TURK-SER yayını](https://dergipark.org.tr/en/download/article-file/5711339) 90 konuşmacı ve 2.150 kayıt bildiriyor. Gerçek cümlelerle doğrulama için ilk tercih bu veri seti. Makalede yazara başvuru yolu belirtiliyor. [Gönderilmemiş talep taslağı](TURK_SER_ERISIM.md)

[Turkish Emotional Speech 11h](https://huggingface.co/datasets/atasoglu/turkish-emotional-speech-11h/tree/37bfa4852c47d03b90f1b7f2f751731144828eb5) Apache 2.0 lisanslıdır. Kayıtlar sentetiktir. Duygu alanı üretim sırasında hedeflenen duyguyu gösterir. Etiketlerin insanlar tarafından doğrulandığı varsayılmadı.

## Tasarım

- 9.783 kayıttan normal tarzda, DuyguLab süre sınırları içinde (0,2–6 saniye) kalan mutlu, üzgün, sakin ve kızgın cümleler seçilir. Nötr dışarıda kalır. Otomatik hakem skoruna göre eleme yapılmaz.
- Kimliğe göre sıralandıktan sonra her ses ve duygu çiftinden 10 kayıt seçilir (tohum 19). Beş sentetik ses, dört duygu, 200 farklı cümle. Bu bir pilot örneklemdir.
- Aşama 17 ile aynı sabit %50 Emotion2Vec+ Base ve %50 HuBERT temsili kullanılır. Kodlayıcılar sabittir. Çekirdek ridge için gama ve düzenlileştirme katsayısı 0,25 alınır.
- `deployed` tüm TurEV-DB ile eğitilmiş mevcut modeli doğrudan sentetik cümlelere uygular.
- `synthetic_only` ve `synthetic_mixed` her turda bir sentetik sesi dışarıda tutar. İkincisi eğitimde TurEV-DB kayıtlarını da kullanır.
- `human_only` ve `human_mixed` her turda bir TurEV-DB konuşmacısını dışarıda tutar. İkincisi eğitimde 200 sentetik kaydı da kullanır. Kontrol tahminleri Aşama 14 sabit 0,5 sütunuyla kayıt bazında doğrulanır. Ana tezdeki iç seçimli %80,58 farklı bir protokoldür.
- Başarı ölçüleri tüm test tahminleri üzerinden hesaplanır. Matris satırları hedef, sütunları tahmindir. Sıra mutlu, üzgün, sakin, kızgın. Testler keşifseldir. Sentetik ses ve gerçek tek kelime sonuçları doğal insan cümleleri için başarı tahmini vermez.

## Yeniden çalıştırma

SER dizinindeki mevcut Aşama 17 ortamı, model dosyaları ve pyarrow 25.0.1 gerekir. Parquet dosyaları runs/stage19 içinde hazırsa yalnızca son komutu çalıştırın. Yeniden indirme gerekirse aşağıdaki komutlar eksik dosyaları alır. Her dosyanın SHA-256 değeri kodda doğrulanır.

```sh
mkdir -p runs/stage19
url=https://huggingface.co/datasets/atasoglu/turkish-emotional-speech-11h/resolve/37bfa4852c47d03b90f1b7f2f751731144828eb5/data
for i in 0 1 2 3 4
do
    file="runs/stage19/part$i.parquet"
    if [ "$i" = 0 ]; then file=runs/stage19/pilot.parquet; fi
    test -f "$file" || curl -fL --retry 2 "$url/train-0000${i}-of-00005.parquet" -o "$file"
done
.venv/bin/python stage19.py
```

Özellikler runs/stage19/pilot.npz içinde saklanır. Kodlayıcı veya ses ön işleme yöntemi değişirse bu dosyayı başka bir adla saklayıp özellikleri yeniden çıkarın. Ayrıntılı sonuçlar [ölçütler](tez_asama19/metrics.json), [insan kayıtları](tez_asama19/human.csv) ve [sentetik kayıtlar](tez_asama19/synthetic.csv) dosyalarındadır.

## Pilot bulguları

| Test kayıtları | Eğitim | Doğru | Doğruluk | Makro F1 |
|---|---|---:|---:|---:|
| TurEV-DB | TurEV-DB | 1.404 / 1.735 | %80,92 | 0,8074 |
| TurEV-DB | TurEV-DB ve sentetik | 1.405 / 1.735 | %80,98 | 0,8081 |
| Sentetik | TurEV-DB, mevcut model | 145 / 200 | %72,50 | 0,7231 |
| Sentetik | Sentetik | 151 / 200 | %75,50 | 0,7554 |
| Sentetik | TurEV-DB ve sentetik | 148 / 200 | %74,00 | 0,7396 |

Sentetik eğitim verisi TurEV-DB üzerinde sekiz hatayı düzeltti, yedi yeni hataya yol açtı. Altı konuşmacının üçünde doğru sayısı arttı, ikisinde azaldı, birinde aynı kaldı. Net bir doğru tahminlik fark, canlı modeli değiştirmek için yeterli kanıt sunmuyor.

Mevcut modelin sentetik cümlelerde yaptığı 55 hatanın 31'i sakin ve üzgün arasındaydı. Gerçek cümlelerde bu ayrımın ayrıca incelenmesi önerilir. TURK-SER erişimi sağlanırsa ilk deneyde model sabit tutulmalı ve yalnızca anlamı uyuşan duygu etiketleri karşılaştırılmalı.

Kayıt bazında doğrulama için SER dizininde `.venv/bin/python verify_stage19.py` çalıştırılır.
