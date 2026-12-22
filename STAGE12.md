# Hibrit duygu modelinde iç LOSO ile kayıp fonksiyonu seçimi

## Yöntem

TurEV-DB'nin 1.735 kaydında altı konuşmacı sırayla dış test için ayrıldı. Her dış turda kalan beş konuşmacının dördüyle modeller eğitildi ve beşincisiyle doğrulandı. Her iç örneğin doğru sınıflandırılıp sınıflandırılmadığı sayıldı. En fazla doğru tahmini veren ayar seçildi. Eşitlik halinde ortalama negatif log olabilirliği düşük olan tercih edildi. Dış test kişisinden kayıt, etiket ya da kalibrasyon istatistiği alınmadı.

İç doğrulamada iki konuşmacı dışarıda bırakıldığında, hangisinin dış test hangisinin iç doğrulama olduğu eğitim kümesini değiştirmez. Bu nedenle 15 farklı dört kişilik küme için dokuzar aday eğitildi. Her seçimde yalnız o turdaki iç doğrulama kişisinin tahminleri hesaba katıldı. 135 iç eğitimde tohum 42 kullanıldı. Her dış turda dört kayıp ailesinden kendi içinde en iyi ayarla üçer model eğitildi. 42, 43 ve 44 tohumlarının olasılıkları ortalandı. Önceki kontrol için aynı ayrımlarda saklanan aşama 10 dış tahminleri kullanıldı.

### Mimari ve ayarlar

Emotion2Vec+ Base, Emotion2Vec+ Large ve HuBERT kodlayıcıları sabit tutuldu. Base dalına zaman dikkatli Large dalı 0,25 ve katman dikkatli HuBERT dalı 0,10 katsayısıyla eklendi. Ölçekleyiciler her iç ve dış turda yalnız eğitim kayıtlarına uyarlandı. Önceki hibrit mimarideki konuşmacılar arası denetimli karşıt kayıp tüm adaylarda 0,15 katsayısıyla korundu. Bu aşamada eğitilen bileşenler dikkat katmanları, özellik dalları ve sınıflandırma ile izdüşüm başlıklarıdır.

| Aday | ArcFace marjı (radyan) | Center katsayısı | Focal gamma | Başlangıç öğrenme oranı |
|---|---:|---:|---:|---:|
| baseline | 0 | 0 | 0 | 0,0015 |
| arc1 / arc2 | 0,12 / 0,32 | 0 | 0 | 0,0015 / 0,001 |
| center1 / center2 | 0 | 0,05 / 0,25 | 0 | 0,0015 / 0,001 |
| focal1 / focal2 | 0 | 0 | 1 / 2 | 0,0015 / 0,001 |
| joint1 / joint2 | 0,12 / 0,25 | 0,05 / 0,15 | 1 / 2 | 0,0015 / 0,001 |

ArcFace ölçeği 16'dır. Açısal marj eğitimde sadece hedef sınıfa uygulanır. Center Loss, 128 boyutlu temsiller ile sınıf merkezleri arasındaki eleman başına ortalama kare farkın yarısıdır. Merkezler her mini grupta 0,5 adımla ve sınıf sayısına göre güncellenir. Focal Loss doğru sınıf olasılığı arttıkça örneğin ağırlığını düşürür. Üçlü adayda marjlı skorlara Focal Loss uygulanır ve merkez cezası eklenir. Kontrol ve yalnız Center kollarında 0,05 etiket yumuşatma kullanılır. Ayarlar birlikte değiştiği için tek bir katsayının nedensel etkisi bu deneyden çıkarılamaz.

AdamW, 0,03 ağırlık azaltma, kosinüs öğrenme oranı, 16 dönem ve 128 kayıtlık mini gruplar kullanıldı. Teste göre dönem seçilmedi. Ana ölçüt tüm katlarda birleştirilmiş tek kayıt doğruluğudur. Kişi başına eşit ağırlıklı ortalama ayrıca metrics.json içinde yer alır.

## Tekrarlama ve dosyalar

SER dizinindeki önceki temiz özellik önbellekleri ve aşama 10 çıktıları gereklidir. Yeni deney için aşağıdaki komutlar işleri tek süreçte yürütür. Bu çalıştırmada aynı görevler üç yerel sürece bölündü.

```sh
run=runs/stage12-yeni
mkdir -p "$run"
python3 stage12_train.py "$run" 0 1
python3 stage12.py "$run" 0 1
python3 stage12.py "$run"
```

Raporlanan deney runs/20261222-stage12 altındadır. search_1.csv ile search_6.csv iç doğrulama skorlarını, choice dosyaları seçimleri içerir. selected kontrol dahil seçim, new_best yalnız yeni adaylar arasındaki seçim, ensemble ise dört ailenin eşit ağırlıklı olasılık ortalamasıdır. speakers.csv sütunlarında doğru tahmin sayıları yer alır.

Kullanım için her ailenin ayarı tüm 15 iç eğitim kümesinin dışarıda kalan kişilere ilişkin sonuçlarıyla seçildi. Her kayıt bu seçimde beş kez temsil edildi. Ardından tüm kayıtlarla yeniden eğitim yapıldı. Bu modellerin eğitim başarısı dış test sonuçlarına dahil edilmedi. Tek WAV tahmini için önceden işlenmiş 16 kHz mono kayda ve üç sabit kodlayıcının yerel önbelleğine ihtiyaç vardır.

```sh
.venv/bin/python -m unittest -v test_stage12
.venv/bin/python stage12_predict.py runs/20261222-stage12/joint_full.pt kayit.wav
```

## Sonuçlar

| Tek kayıt LOSO yöntemi | Doğru / 1.735 | Doğruluk | Macro F1 |
|---|---:|---:|---:|
| Önceki hibrit | 1.345 | %77,52 | 0,7724 |
| ArcFace | 1.344 | %77,46 | 0,7717 |
| Center Loss | 1.346 | %77,58 | 0,7734 |
| Focal Loss | 1.331 | %76,71 | 0,7651 |
| Üç kayıp birlikte | 1.332 | %76,77 | 0,7647 |
| Tüm adaylar arasında iç LOSO seçimi | 1.342 | %77,35 | 0,7705 |
| Dört ailenin eşit ağırlıklı ortalaması | 1.341 | %77,29 | 0,7702 |

| Test kişisi | N | İç seçim | Seçilenin doğru sayısı | Center doğru sayısı | Önceki hibrit doğru sayısı |
|---|---:|---|---:|---:|---:|
| 1157 | 150 | arc2 | 144 | 143 | 144 |
| 1234 | 328 | center2 | 231 | 231 | 234 |
| 1358 | 328 | arc1 | 240 | 250 | 246 |
| 1984 | 328 | arc2 | 256 | 256 | 255 |
| 6783 | 328 | center2 | 268 | 268 | 268 |
| 7895 | 273 | arc2 | 203 | 198 | 198 |

Tüm adaylar arasında iç LOSO ile seçim yapan işlemin genel sonucu %77,35'tir. Center Loss ailesinin kendi içinde seçilen ayarları beş dış turda center2, 7895 için center1 oldu. Bu aile dış sonuçlar karşılaştırıldığında en yüksek doğruluğu verdi. Önceki hibritin 11 hatası düzelirken 10 yeni hata oluştu. Bir doğru farkı güvenilir üstünlük göstergesi değildir. En az 1.389 doğru gerektiren %80 üzeri hedef için 43 ek doğru gerekir. Center Loss modelinde 389 hatanın 138'i sakin ve üzgün sınıfları arasında gerçekleşti.

Tüm veriyle yeniden eğitim seçiminde arc2, center2, focal1 ve joint2 kullanıldı. Tüm adayları kapsayan son seçim arc2 oldu. Tek bir full dosyasının eğitim başarısı ile yukarıdaki dış test puanları karıştırılmamalıdır. Önceki geliştirmelerde aynı altı konuşmacının sonuçları incelendiğinden bağımsız bir dış veri kümesinde doğrulama gereklidir.

Beş otomatik kontrol geçti. Dış etiketler değiştirildiğinde iç puanlar ve seçimler değişmedi. Kayıtlı modellerin dış kat tahminleri, ölçütler, kayıp gradyanları ve tek WAV örneği ayrıca kontrol edildi.
