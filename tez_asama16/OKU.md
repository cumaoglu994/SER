# Aşama 16 · Tek kayıt LOSO bileşen analizi

Bilesen_analizi.md düzenlenebilir tez metnidir. Grafiklerin 350 dpi PNG ve vektörel PDF sürümleri grafikler dizinindedir. CSV dosyaları UTF-8 biçimindedir. Bu çalışma 14. aşamanın konuşmacı bağımsız ana modeli ile sınırlıdır. Kayıt bazlı %95,10 modelinin deneyleriyle birleştirilmedi.

## Tekrar üretim

SER dizinindeki önceki kaynak kodu, runs/stage14-* sonuçları, temiz ses özellikleri ve Python ortamı gereklidir. Paket model ağırlıkları, ham ses veya önceki aşamaların tüm verilerini içermez. Komutlar sırayla uygulanır. İlk adım ara tabloları oluşturur, ikinci adım doğrusal iç aramayı ekleyip Holm düzeltmesini 38 karşılaştırma için günceller. Rapor metni bu çalıştırmaya özgüdür.

```sh
.venv/bin/python stage16.py
.venv/bin/python stage16_linear.py
.venv/bin/python verify_stage16.py
.venv/bin/python stage16_report.py
```

## Karşılaştırma düzeni

- 28 değişiklik için dış katlarda ridge sınıflandırıcısı yeniden eğitildi. Referans model de yeniden eğitilip orijinal dış karar skorlarıyla karşılaştırıldı. Ön eğitimli kodlayıcılar sabit kaldı. Koşullu etkiler birbirine eklenemez.
- Dokuz kısıtlı aramada 14. aşamadaki altı ses kümesi ve altı ağırlığın kayıtlı iç skorları kullanıldı. Her dış turda yalnızca uygun adaylar arasında iç doğrulama doğru sayısı, eşitlikte düşük ortalama kare hata esas alındı. Doğrusal çekirdek için 36 adayın 15 farklı dört kişilik ve altı beş kişilik eğitim kümesinde toplam 756 uyumu yeniden hesaplandı.
- Tek temiz, tek kırpılmamış, temiz + dolgulu, temiz + kırpılmamış, dolgulu + kırpılmamış ve üçlü ses kümeleri adaydı. Tek dolgulu sürüm yalnız sabit ayar kontrolüdür. no_clean yalnız temiz sürümü kullanan bir dış turda değişiklik yapar. unpad, dolgulu sürümü temiz sürümle değiştirir ve zaten temiz sürüm içeren turda bu sürüm iki kez ağırlık alır. Sürüm işlemleri yalnız Base dalına uygulanır.
- Ana modelde HuBERT ağırlığı 0 ile 0,5 arasında 0,1 adımla seçildi. Çekirdek exp(−0,25 × karesel Öklid mesafesi / 2), ridge katsayısı 0,25 idi. no_norm koşulunda kayıt başına L2 ölçekleme yerine her özellik bloğunun eğitim kümesindeki vektör normlarının kareli ortalamasının karekökü kullanıldı. Doğrusal çekirdek iç çarpımı kullandı. no_mean ve no_std her iki kodlayıcıya uygulandı.
- İşaret sınamasında her kişinin iki model arasındaki doğru sayı farkının işareti topluca değiştirildi. 64 olasılıkta gözlenen mutlak fark kadar veya daha büyük farkların oranı hesaplandı. Holm ailesine iki referans hariç 38 karşılaştırma dahil edildi. Altı konuşmacı, örtüşen eğitim kümeleri ve önceki aşamalarda aynı verinin kullanılması, bu sonuçların keşifsel yorumlanmasını gerektirir.
- Aralıklar 46.656 sıralı konuşmacı örnekleminde kayıt bazlı eşleştirilmiş doğruluk farkının %2,5 ve %97,5 yüzdelikleridir. Her örneklemde mevcut dış tahminler kullanıldı, model tekrar eğitilmedi. Aralıklar çoklu karşılaştırma düzeltmesi içermez.

## Tablo alanları

sonuclar.csv içinde full ve sel_full aynı referansın iki kez doğrulanmasıdır. sel_ öneki kısıtlı iç seçimi gösterir. accuracy, f1, uar oran, pp, low, high yüzde puandır. net tam modelin doğru sayısı eksi karşılaştırılan modelin doğru sayısıdır. helped tam modelin düzelttiği, hurt yanlış yaptığı önceki doğruları, changed değişen tüm sınıf tahminlerini sayar. positive ve negative tam modelin daha iyi ve daha kötü olduğu kişi sayılarıdır. sinif.csv içinde pp duyarlılık farkıdır. skorlar.npz ve dogrusal_skor.npy dosyalarında sınıf sırası Mutlu, Üzgün, Sakin, Kızgın şeklindedir. Satırlar tahminler.csv ile aynı sıradadır.
