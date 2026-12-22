# DuyguLab · Savunma kılavuzu

## Başlatma

1. Mac'te SER klasöründeki **DuyguLab.command** dosyasını çift tıklayın. Model yüklenirken Terminal penceresini açık bırakın. Tarayıcı otomatik açılır. Açılmazsa Terminal'de “Hazır” satırındaki adresi Chrome'a kopyalayın. Adres her başlatmada değişebilir.
2. Model hazır göstergesini kontrol edin. Mikrofonu başlat düğmesine basıp tarayıcıya mikrofon izni verin. Gerekirse macOS sistem ayarlarındaki Gizlilik ve Güvenlik bölümünden tarayıcı için mikrofon erişimini açın. Sekmeyi ön planda tutun.
3. Bir sözcüğü belirgin bir tonla söyleyip yarım saniye duraklayın. Tahminler sağda, son sekiz sonuç altta görünür. Sağ üstteki simge tam ekranı açar. Durdur mikrofonu kapatır. Döner ok oturum sonuçlarını siler.
4. Sunum sonunda mikrofonu durdurun ve Terminal'de Control + C ile sunucuyu kapatın. Başlatıcıyı SER klasöründen taşımayın. Finder'dan takma ad oluşturabilirsiniz.

Alternatif olarak SER klasöründe Terminal'den çalıştırın.

```sh
.venv/bin/python stage17.py --open
```

Varsayılan adres http://127.0.0.1:8717/ olur. İkinci bir örnek açmak gerekiyorsa boş bağlantı noktası için --port 0 ekleyin.

## Yaklaşık iki dakikalık gösterim

- **0–30 saniye** · Örnek kayıtlar bölümünde “Sevgi” seçiliyken mutlu, üzgün, sakin ve kızgın kayıtlarını sırayla dinletin. Sözcük ve konuşmacı aynı kalır. Veri seti etiketi solda, modelin hesapladığı sınıf sağda görünür.
- **30–60 saniye** · “Mikrofonu başlat” düğmesine basın. “Bugün” sözcüğünü farklı tonlarda tekrarlayın. İfadeler arasında kısa duraklayın. Mikrofonu durdurun.
- **60–90 saniye** · Ses dosyası sekmesine geçin. İzinli bir WAV dosyası seçin ya da sürükleyin. Savunmadan önce bu bilgisayarda dosyayı sınayın. Desteklenen biçimler tarayıcının ses çözücüsüne bağlıdır. Sınır 25 MB ve 60 saniyedir.
- **90–120 saniye** · “Güneş” sözcüğünün sakin örneğini oynatın. Model bu örneği üzgün olarak sınıflandırıyor. Tezdeki 337 hatanın 121'inin bu iki sınıf arasında olduğunu açıklayın. Model hakkında düğmesinden değerlendirme düzenini gösterin.
- Mikrofon veya salon gürültüsü sorun yaratırsa hazır örnekleri kullanın. Oynatma öncesi bilgisayarın ses çıkışını kontrol edin.

## Sonucu açıklamak için

“Modelim sesin dört duygu etiketinden hangisine daha çok benzediğini tahmin ediyor. Altı konuşmacının sırayla eğitim dışında tutulduğu iç içe LOSO deneyinde 1.735 kayıt üzerinde %80,58 doğruluk elde ettim. Bu oran kontrollü veri setine ait. Yeni kişilerin serbest konuşmasındaki başarının ayrıca ölçülmesi gerekiyor.”

## Teknik sınırlar

- Mikrofon ve dosya modları aşama 14'ün pad-raw modelini kullanır. Tam veriyle eğitilen bu modelde her iki kodlayıcının ağırlığı 0,5'tir. Base için kırpılmamış ve iki ucuna 150 ms sessizlik eklenen temiz sürümün özellikleri ortalanır. HuBERT temiz kaydı kullanır. Karar skorları negatif olabilir ve yüzde güven olarak yorumlanamaz. Gösterilen süre yalnız sunucudaki ses işleme ve model süresidir.
- Örnekler TurEV-DB'nin 1984 kodlu konuşmacısına aittir. Sunucu bu kişinin 328 kaydını dışarıda bırakıp kalan 1.407 kayıtla dördüncü kat sınıflandırıcısını oluşturur. Seçili sekiz WAV oynatılırken yeniden kodlanır. Aynı ses dosya olarak elle yüklenirse tam veri modeli çalışır. Bu durum bağımsız test sayılmaz.
- Mikrofon sesi 40 ms bloklarda enerjiye göre bölünür. Yaklaşık 360 ms sessizlikte veya 3 saniyede bir tahmin alınır. Sistem yoğunken yalnız son bekleyen parça tutulur. Gürültü tetikleme yapabilir. Tarayıcı sekmesi gizlenirse kayıt kesilir.
- Dosya tarayıcıda tek kanala çevrilir. En fazla üç saniyelik eş uzunluklu parçaların karar skorları süreyle ağırlıklandırılır. Çok düşük seviyeli parçalar atlanır. Bu uzun kayıt yöntemi ve mikrofon bölütlemesi için ayrıca doğruluk ölçülmedi.
- Sunucu yalnız 127.0.0.1 üzerinden erişilebilir. Uygulama kullanıcı sesini diske yazmaz veya uzak servise göndermez. Geçmiş sayfa belleğindedir. Yerel ağırlıklar ve eğitim özellikleri gerektiğinden tek başına HTML dosyası başka bilgisayarda çalışmaz.

## Doğrulama

```sh
.venv/bin/python -m unittest -v test_stage17
```

Testler sekiz örneğin önceki dış tahminleriyle eşleşmesini, dosya skorlarının aşama 14 ile uyumunu ve geçersiz girdileri kontrol eder. Tarayıcı testi ayrıca Chrome'da sanal mikrofonla yürütüldü. Gerçek mikrofonla prova yapılmalıdır.
