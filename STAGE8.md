# Konuşmacı normalizasyonu ve veri artırma ile LOSO

## Deney tasarımı

TurEV-DB'deki 1.735 kayıt için altı dış kat kullanıldı. Her turda bir konuşmacının tüm örnekleri test için ayrıldı. Konuşmacı kimliği dosya adının ilk sayısal alanıdır. Aynı kaydın türevleri farklı katlara dağılmadı. Testte yalnız özgün seslerden türetilmiş özellikler kullanıldı.

Yedinci aşamanın %47,15 doğruluk veren 76 skorlu RBF-SVM modeli tarihsel karşılaştırmadır. Bu aşamada yöntemleri kontrollü karşılaştırmak üzere Wav2Vec 2.0, HuBERT ve openSMILE temsillerinden çoklu çekirdekli bir ridge sınıflandırıcısı eğitildi. Önceki LoRA ve ağaç modelleri bu sınıflandırıcıda kullanılmadı. Yöntemlerin etkisini ölçmek için bu aşamanın kendi kontrol kolu esas alınmalıdır.

### Girdiler

- Wav2Vec 2.0 Base katmanları 2, 6, 9 ve 12. HuBERT Base LS960 katmanları 2, 4, 6, 9 ve 12. Her katmanın zaman ortalaması ile standart sapması birleştirildi. Ön eğitimli kodlayıcılar sabit tutuldu.
- Hazır 1.582 boyutlu openSMILE vektörleri özgün kayıttan geldi. Wav2Vec ve HuBERT için ayrı ayrı %40, openSMILE için %20 ağırlık kullanıldı. Her kodlayıcının ağırlığı katmanlarına eşit dağıtıldı.
- Her kayıt için 0,94 ve 1,06 hız çarpanıyla iki yeni sürüm oluşturuldu. Yeniden örnekleme hem perdeyi hem süreyi değiştirir. Her sürüme 30 dB sinyal-gürültü oranında Gauss gürültüsü eklendi. 3.470 türevin özellikleri yerelde önceden çıkarıldı. Sınıflandırıcıya yalnız eğitim konuşmacılarının türevleri girdi. Artırmada eğitimdeki her özgün kaydın normalize edilmiş üç ses temsili ortalandı ve yeniden birim uzunluğa getirildi. Böylece örnek sayısı yapay olarak üçe katlanmadı.

### Karşılaştırılan koşullar

1. **Kontrol (raw)**. Her özellik eğitim bölümünün ortalaması ve standart sapmasıyla ölçeklendi.
2. **Tek kayıt (projection)**. Beş eğitim konuşmacısının merkezleri arasındaki dört yön QR ayrıştırmasıyla belirlendi ve bu yönlerdeki bileşenler tüm vektörlerden çıkarıldı. Yeni kişinin başka kayıtları gerekmez.
3. **Etiketsiz kalibrasyon (calibrated)**. Her kişi için kayıtlar sabit tohumla ikiye bölündü. Bir yarıdaki örnekler diğer yarının ortalaması ve varyansıyla normalize edildi. Eğitim ve test kişileri ayrı tutuldu. Standartlaştırılmış özelliklerin varyansı %85 örnek varyansı ve %15 birim varyans karışımıyla düzenlendi. Test kişisinin etiketleri kullanılmadı. Bu koşul, aynı kişiden 75–164 ayrı etiketsiz örneğe erişim gerektirdiği için ilk kez duyulan tek bir kayıtla eşdeğer değildir.

Her koşul artırmalı ve artırmasız çalıştırıldı. Özellikler ±5 sınırında kırpılıp birim uzunluğa getirildi. Birleşik RBF çekirdeğinde gamma 0,4, ridge düzenleme katsayısı 0,08 ve tohum 42 kullanıldı. Test katlarına göre parametre seçilmedi. Veri seti önceki deneylerde de kullanılmıştır. Altı konuşmacıdan elde edilen bu sonuçlar bağımsız bir dış veri setindeki doğrulamanın yerini tutmaz.

## Yeniden çalıştırma

SER dizininde yerel model önbelleği ve önceki deneylerin kaydedilmiş dosyaları kullanılır. İlk komut artırılmış temsilleri yeniden üretir. Bunlar hazırsa ikinci komuttan başlanabilir.

```sh
python3 stage8_augment.py
python3 stage8.py
python3 -m unittest -v test_stage8
```

predictions.csv satır bazında tahminleri, speakers.csv kişi bazında doğru sayılarını, metrics.json toplu ölçütleri içerir. joblib dosyaları tüm verilerde tekrar eğitilmiş kullanım modelleridir. Dış kat başarısı bu dosyalarla ölçülmedi. stage8_predict.py hazır özellikler bekler. Kalibre edilmiş modelde tahmin edilecek örneklerden ayrı kalibrasyon kayıtları verilmelidir.

## Sonuçlar

Son deney dizini runs/20261222-194015-stage8. Ölçütler her kayıt yalnız bir kez testte yer alacak biçimde 1.735 tahmin üzerinden hesaplandı.

| Koşul | Doğru | Doğruluk | Macro F1 |
|---|---:|---:|---:|
| Önceki aşamanın 76 skorlu modeli | 818 | %47,15 | 0,4389 |
| Yeni sınıflandırıcı, kontrol | 921 | %53,08 | 0,5202 |
| Yalnız hız ve gürültü artırması | 866 | %49,91 | 0,4912 |
| Tek kayıt, konuşmacı yönlerini çıkarma | 943 | %54,35 | 0,5357 |
| Tek kayıt, aynı yöntem ve ses artırması | 872 | %50,26 | 0,4904 |
| Etiketsiz kalibrasyon | 1.049 | %60,46 | 0,5857 |
| Kalibrasyon ve ses artırması | 954 | %54,99 | 0,5147 |
| Kalibrasyon ve hız değişiminin ortalama yönlerini çıkarma | 1.039 | %59,88 | 0,5789 |
| Tek kayıt, konuşmacı yönlerini çıkarma ve özellik karışımı | 942 | %54,29 | 0,5355 |
| Kalibrasyon ve özellik karışımı | 1.033 | %59,54 | 0,5759 |

İlk karşılaştırmadan sonra ek keşif deneyleri yapıldı. calibrated_shift_aug modelinde her hız için eğitim kayıtlarındaki ortalama özellik kayması çıkarıldı. within_class seçeneği farklı konuşmacıların merkezlerini her duygu için ayrı hesapladı. Bu model artırmasız %53,83, hız kayması düzeltmesiyle %52,97 verdi. Son olarak her eğitim kaydı aynı duyguyu farklı bir kişinin söylediği rastgele bir eğitim kaydıyla eşlendi. Birim vektörlerin toplamı yeniden normalize edilerek eğitim kümesine eklendi. Bu deney için stage8.py sonrasında `python3 stage8_mix.py runs/20261222-194015-stage8` çalıştırıldı. Sonuçlar mix_predictions.csv dosyasındadır.

Ses artırma ve özellik karıştırma bu koşullarda kalibrasyonun tek başına verdiği başarıyı geçmedi. En iyi tek kayıt ve kalibrasyon modelleri sırasıyla projection.joblib ve calibrated.joblib dosyalarındadır. Kalibrasyon koşulunda 408 sakin kaydın 119'u tanındı, 189'u üzgün olarak tahmin edildi. Eşik yalnız kalibrasyonla aşıldı. Aynı altı kişi üzerinde birden fazla deney yapılması ve kalibrasyon için çok sayıda kayıt gerekmesi nedeniyle bu bulgu gerçek zamanlı tek kayıt performansı olarak yorumlanmamalıdır.
