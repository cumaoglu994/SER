# HuBERT ve Wav2Vec 2.0 LoRA deneyi

## Eğitim düzeni

Temiz TurEV-DB sesleri 16 kHz'de okundu. Dosya içeriği her kayıt için kontrol edildi. Wav2Vec 2.0 Base ve HuBERT Base LS960 ayrı ayrı çalıştırıldı. Sürümler stage6_features.py ve wav_features.py içinde sabitlendi. HuBERT Base LS960 Türkçeye özel bir model değildir.

- Wav2Vec 2.0'ın ilk 11 Transformer bloğundan çıkan zaman dizileri saklandı. Son blokta sorgu ve değer izdüşümlerine r=8, alfa=16 ile 24.576 eğitilebilir LoRA parametresi eklendi. Özgün ağırlıklar sabit tutuldu. Son katman ortalama ve standart sapmasından 1.536 girdi alan doğrusal sınıflandırıcı ayrıca eğitildi. Eş zamanlı kontrol kolunda sabit Wav2Vec çıktılarının üzerine aynı başlangıçlı ayrı bir sınıflandırıcı eğitildi.
- Her eğitim altı dönem sürdü. AdamW, kosinüs öğrenme oranı, LoRA için 0,0007 ve başlık için 0,002 başlangıç oranı kullanıldı. Kayıp fonksiyonu 0,03 etiket yumuşatmalı çapraz entropidir. Son dönem kullanıldı. Normalizasyon istatistikleri yalnız eğitim bölümünden hesaplandı.
- HuBERT'in 2, 4, 6, 9 ve 12. katmanlarında zaman ortalaması ile standart sapma çıkarıldı. Her kayıt 5 × 1.536 = 7.680 özellik taşır. Kodlayıcı sabittir. Eğitimde beş tek katman ve üç birleşik RBF çekirdekli ridge sınıflandırıcısı kullanıldı.
- Önceki aşamanın beş kayıt bazlı dış katı ve üç iç katı korundu. Her dış kat için 1.388 eğitim ve 347 test kaydı bulunur. LoRA, kontrol sınıflandırıcısı ve HuBERT sınıflandırıcıları her iç eğitim bölümünde yeniden başlatıldı. Üst modelin eğitiminde yalnız iç kat dışı skorlar kullanıldı. StandardScaler ve C=0,1 lojistik regresyon her dış katın eğitim verisine ayrı uyarlandı.
- Birleşik model 40 önceki akustik skor, 32 HuBERT skoru ve 4 LoRA skorunu kullanır. Önceki skorlar dördüncü aşamanın Wav2Vec 2.0 ve openSMILE Stacking deneyinden gelir. Bu karşılaştırmada metin kullanılmadı. Aynı kişiler eğitim ve testte bulunabilir. Önceki aşamalarda da incelenen bu katlar geliştirme karşılaştırmasıdır. Bağımsız nihai test yapılmadı.

## Yeniden çalıştırma

SER klasöründe requirements-wav.txt ortamını, yerel model önbelleğini ve runs/20261222-182848-wav-stack deneyini kullanın. İlk komut iki özellik dosyasını yeniden oluşturur. İkinci komutun oluşturduğu yeni dizini sonraki komutlara geçirin.

```sh
python3 stage6_features.py
python3 stage6_lora.py
run=runs/20261222-190307-stage6
python3 stage6_inner.py "$run"
python3 stage6_hubert.py "$run"
python3 stage6_stack.py "$run"
python3 stage6_rbf.py "$run"
python3 stage6_ablation.py "$run"
sh stack_python.sh -m unittest -v test_stage6
```

Kullanım için lora_full.pt son katmanın LoRA ağırlıklarını, normalizasyon değerlerini ve sınıflandırıcıyı içerir. hubert.joblib HuBERT özelliklerinden öğrenilen sınıflandırıcıları, stack.joblib üst modelleri içerir. Önceki Stacking modeli ve dondurulmuş kodlayıcılar ayrıca gerekir. stage6_predict.Predictor hazır özelliklerle çalışır. Tüm veride yeniden eğitilmiş bu dosyalar dış test sonuçlarının hesaplanmasında kullanılmadı.

## Deney sonucu

İlk birleşik modelde lojistik regresyon 1.642 doğru tahmin üretti. Bu sonuç görüldükten sonra aynı 76 skora StandardScaler ve RBF-SVM (C=2, gamma=scale) uygulanarak ek bir araştırma deneyi yapıldı. Ölçekleme ve üst model her dış katta yalnız iç eğitim tahminlerinden öğrenildi. RBF-SVM 1.650/1.735 doğru, %95,10 doğruluk ve 0,9505 Macro F1 verdi. Önceki %94,47'ye kıyasla 11 ek doğru elde edildi. Beş test katındaki doğru sayıları sırasıyla 323, 332, 329, 331 ve 335 oldu. Her katta 347 kayıt bulunur. %95 eşiği tüm katların toplamında geçildi. Model seçimi sırasında bu katların sonuçları görüldü. Bu nedenle skor bağımsız doğrulama gerektiren bir geliştirme bulgusudur.

### Aynı RBF-SVM ile bileşen kontrolü

| Girdiler | Doğru | Doğruluk | Macro F1 |
|---|---:|---:|---:|
| Önceki 40 akustik skor | 1.630 | %93,95 | 0,9388 |
| HuBERT | 1.548 | %89,22 | 0,8899 |
| HuBERT ve LoRA | 1.545 | %89,05 | 0,8885 |
| Önceki skorlar ve LoRA | 1.634 | %94,18 | 0,9413 |
| Önceki skorlar ve HuBERT | 1.644 | %94,76 | 0,9472 |
| Önceki skorlar, HuBERT ve sabit Wav2Vec son katman başlığı | 1.646 | %94,87 | 0,9483 |
| Önceki skorlar, HuBERT ve LoRA | 1.650 | %95,10 | 0,9505 |

Yalnız son katmandan eğitilen doğrusal başlıklarda LoRA ve sabit kodlayıcı ayrı ayrı 1.136 doğru (%65,48) verdi. Birleşik RBF modelinde sabit başlığı LoRA ile değiştirmek dört ek doğru sağladı. Bu küçük fark istatistiksel üstünlük kanıtı olarak yorumlanmamalıdır.

### Hatalar

| Gerçek / Tahmin | Mutlu | Üzgün | Sakin | Kızgın |
|---|---:|---:|---:|---:|
| Mutlu | 337 | 5 | 7 | 8 |
| Üzgün | 2 | 456 | 24 | 1 |
| Sakin | 1 | 25 | 379 | 3 |
| Kızgın | 5 | 0 | 4 | 478 |

85 hatanın 49'u sakin ve üzgün arasındadır. RBF sonuçları rbf_metrics.json, rbf_predictions.csv, confusion_rbf.csv ve rbf_ablation.csv dosyalarında saklanır. metrics.json ilk aşamadaki doğrusal üst modelleri ve tek başına LoRA kontrolünü içerir.

### Kayıtlı RBF modelini kullanma

stage6_predict.Predictor varsayılan olarak rbf.joblib kullanır ve 0 mutlu, 1 üzgün, 2 sakin, 3 kızgın olmak üzere sınıf kimlikleri döndürür. Kodlayıcılar ve önceki deney dosyaları ayrıca yerelde bulunmalıdır. Aşağıdaki örnek stack_python.sh ortamında hazır özellikleri kullanır.

```python
from pathlib import Path
import numpy as np
from egit import load_data
from stage6_lora import inputs
from stage6_predict import Predictor
from veri_hazirla import CLEAN

model = Predictor(Path("runs/20261222-190307-stage6"))
_, frames, _ = inputs()
with np.load(CLEAN/"hubert.npz") as h, np.load(CLEAN/"wav_base.npz") as w:
    print(model.predict(frames[:6], h["X"][:6], load_data()[1][:6], w["X"][:6].reshape(6,-1)))
```
