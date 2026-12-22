# DuyguLab yayını · emotion.khidmatgo.com

## Sunucuyu kontrol edin

Bu paket Linux x86-64, Python 3.12 veya 3.13 ve WSGI için hazırlandı. Testler macOS üzerinde Python 3.14 ile yapıldı. cPanel'de **Setup Python App** veya eşdeğer bir Passenger desteği, CPU için PyTorch ve ONNX Runtime kurulumu ve yeterli bellek gerekir. Başlangıç için tek uygulama süreci, 4 GB RAM ve 6 GB boş disk planlayın. Bunlar tahmini değerlerdir. Hosting hesabının işlem başına RAM ve CPU kotalarını ayrıca kontrol edin. Sadece PHP ve statik dosya desteği olan bir pakette analiz çalışmaz.

## cPanel kurulumu

1. **Domains → Create A New Domain** ekranında Registered Domain seçin. Etki Alanı kutusuna `emotion.khidmatgo.com` yazın. **Share document root** işaretini kaldırın. Ana siteden ayrı, boş bir belge kökü seçin. Alt alan adının DNS kaydını hosting sunucusuna yönlendirin.
2. SSL sertifikasını etkinleştirin ve **Force HTTPS Redirect** seçeneğini açın. Mikrofon için HTTPS gerekir.
3. **Setup Python App → Create Application** ekranında aşağıdaki değerleri kullanın. Uygulama kökü, web üzerinden doğrudan erişilen tüm klasörlerin dışında kalmalı.

| Alan | Değer |
| --- | --- |
| Python version | 3.12 veya 3.13 |
| Application root | `apps/emotion` |
| Application URL | `emotion.khidmatgo.com` ve kök yol `/` |
| Application startup file | `passenger_wsgi.py` |
| Application Entry point | `application` |

4. Yeni uygulamayı oluşturun. Dosya Yöneticisi veya SFTP ile `emotion.khidmatgo.com.zip` dosyasını özel `~/apps/emotion/` klasörüne yükleyip orada açın. Yaklaşık 778 MiB boyutundaki ZIP, iki modelin ağırlıklarını içerir. Otomatik oluşturulan örnek başlangıç dosyası varsa paketteki dosyanın kullanıldığını doğrulayın. `passenger_wsgi.py`, `requirements.txt`, `models/` ve `demo17/` doğrudan uygulama kökünde olmalı. ZIP'i veya içeriğini public_html ya da alt alan adının belge köküne koymayın.
5. Panelde uygulama için gösterilen sanal ortam etkinleştirme komutunu Terminal'de çalıştırın. Ardından aşağıdaki komutları kullanın.

```sh
cd ~/apps/emotion
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -c "import passenger_wsgi; print('Model hazır')"
```

6. Uygulamayı **Restart** ile yeniden başlatın. Her süreç iki modeli de belleğe yükler. Mümkünse tek süreçle başlayın. Herkese açmadan önce hosting tarafında /analyze için istek hızı ve eşzamanlı bağlantı sınırı ayarlayın. Mikrofonun art arda kısa istekler gönderdiğini dikkate alın.

## Yayın kontrolü

- https://emotion.khidmatgo.com/status adresinde `{"samples": [], "words": {}}` beklenir. İlk açılışta modeller yüklenir. 503 durumunda Passenger hata günlüğünü, sanal ortamı ve bellek kotasını kontrol edin.
- https://emotion.khidmatgo.com adresinde “Model hazır” görünmeli. İzinli kısa bir WAV dosyası ve mikrofonla ayrı ayrı deneyin.
- `/passenger_wsgi.py`, `/requirements.txt` ve `/data/clean/manifest.csv` adresleri dosya içeriği döndürmemeli. İçerik görünürse yayını kapatıp belge kökünü düzeltin.
- Ses parçaları sunucuya iletilir. Uygulama bunları dosyaya yazmaz. Hosting sağlayıcısının kayıt ve geçici tampon ayarlarını, veri seti ve model kullanım izinlerini yayın öncesi kontrol edin. Ham örnek kayıtlar web paketine dahil edilmedi.

## Python desteği yoksa

Aynı arşivi bir Linux VPS üzerinde özel bir klasöre açıp sanal ortamda yukarıdaki kurulumu yapın. Ek olarak `python -m pip install gunicorn` çalıştırın. Uygulama klasöründe `gunicorn --workers 1 --bind 127.0.0.1:8717 --timeout 120 passenger_wsgi:application` komutunu servis olarak çalıştırın. HTTPS ters vekilini bu porta yönlendirin, özgün Host ve Origin başlıklarını koruyun. Alt alan adının DNS kaydını VPS'ye yönlendirin. Ana sitenin DNS kaydını değiştirmeyin.

## Geliştirme bilgisayarında yeniden paketleme

SER klasöründe, eğitim çıktıları ve yerel model önbelleği hazırken çalıştırın.

```sh
.venv/bin/python -m unittest test_stage17
.venv/bin/python build_web.py
.venv/bin/python verify_web.py
```

Yayın için üretilen ZIP'i kullanın. Yerel demo sayfasındaki ses bilgilendirmesi paketleme sırasında web sürümüne uyarlanır.
