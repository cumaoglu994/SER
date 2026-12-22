# Tek kayıttan duygu tanıma için konuşmacı karşıt eğitimi

## Araştırma düzeni

TurEV-DB'deki altı konuşmacı sırayla dışarıda tutuldu. Her turda beş eğitim konuşmacısının seslerinden öğrenilen ağ, altıncı kişinin kayıtlarına tek tek uygulanabilir. Test kişisinin sesleri, etiketleri ve kişi bazlı istatistikleri eğitime ya da ölçeklemeye girmedi. Konuşmacı kimlikleri veri ayrımı ve eğitimdeki yardımcı görev için kullanıldı. Ağın girişinde dosya adı veya konuşmacı kimliği bulunmaz.

Bu düzen, DANN yaklaşımının yalnız kaynak konuşmacıları kullanan alan genelleme uyarlamasıdır. Her eğitim konuşmacısı ayrı bir alan kabul edildi. Ortak temsil iki başlığa gider. Ana başlık dört duygu sınıfını tahmin eder. Yardımcı başlık beş eğitim konuşmacısını ayırmayı öğrenir. Gradient Reversal Layer ileri yönde özdeşliktir. Geri yönde yardımcı başlıktan ortak temsile gelen gradyanı −λ ile çarpar. λ ilk dönemde sıfırdır ve 0,3 × tanh(3 × dönem / 19) ile artar. Kontrol ağında λ her zaman sıfırdır. Böylece aynı başlangıç, veri sırası ve sınıflandırma mimarisinde yardımcı gradyanın etkisi ölçülür.

### Özellikler

1. Akustik deneyde 1.582 openSMILE, 1.536 Wav2Vec 2.0 ve 1.536 HuBERT özelliği birleştirildi. Son iki blok için önceki aşamalardaki katman istatistiklerinin ortalaması kullanıldı.
2. İkinci deneyde [emotion2vec+ Base](https://huggingface.co/emotion2vec/emotion2vec_plus_base) modelinin [ONNX sürümü](https://huggingface.co/pankotaro/emotion2vec-plus-base-onnx) sabit tutularak her 16 kHz ses kaydı ayrı işlendi. Zaman boyunca 768 boyutlu ortalama ve 768 standart sapma birleştirildi. Ön eğitimli modelin sınıflandırma başlığı kullanılmadı. Yerel ağırlık sürümü dann_features.py içinde kayıtlıdır.

Her fold için eğitim ortalaması ve standart sapmasıyla ölçekleme, ±5 kırpma, 128 ve 64 birimli gizli katmanlar, LayerNorm, GELU ve dropout kullanıldı. AdamW öğrenme oranı 0,0015, ağırlık azaltma 0,03 ve grup boyutu 128 olarak belirlendi. Kayıplar duygu için 0,05 etiket yumuşatmalı çapraz entropi, yardımcı görev için eğitim konuşmacısı örnek sayısının tersi ile ağırlıklı çapraz entropidir. Sabit 20 dönem sonunda 42, 43 ve 44 tohumlarındaki üç ağın sınıf olasılıkları ortalandı. Testten erken durdurma ya da eşik seçimi yapılmadı.

## Tekrarlama

SER dizinindeki önceki temiz veriler ve model önbelleği ile çalıştırılır. requirements-dann.txt ortam sürümlerini içerir. İlk komut yerel ONNX ağırlıklarını kullanır. Başka makinede öncelikle dann_features.py içindeki REPO ve REV için emotion2vec_plus_base.onnx dosyasının Hugging Face önbelleğine indirilmesi gerekir.

```sh
python3 dann_features.py
python3 dann.py acoustic
python3 dann.py emotion2vec
python3 -m unittest -v test_dann
```

Her deney dizininde model_1.pt ile model_6.pt arasındaki dosyalar ayrı dış katları, model_full.pt tüm veriyle eğitilen kullanım modelini içerir. Bu son modelin eğitim kayıtları üzerindeki tahminleri başarı hesabına alınmadı. probabilities.npz her tohumun dış test olasılıklarını saklar. speakers.csv içindeki model sütunları doğru tahmin sayısıdır. Tahmin komutuna aynı ön işlemeden geçmiş 16 kHz mono kısa konuşma kaydı verilmelidir.

## Yorum sınırları

Bu sonuçlar altı konuşmacı ve tekrarlanan kısa Türkçe sözcüklerle sınırlıdır. Genel geliştirme boyunca aynı dış katlar yeniden değerlendirildi. Ön eğitim verilerinin TurEV-DB ile örtüşmediği bağımsız olarak doğrulanmadı. Yeni konuşmacılardan oluşan ayrı bir veri kümesindeki başarı bilinmiyor. Birlikte değişen ses temsili ve eğitim yöntemi nedeniyle önceki aşamaya göre toplam fark doğrudan GRL'ye atfedilemez.

## Sonuçlar

Beş eğitim konuşmacısı ve bir test konuşmacısıyla yapılan altı turda her kayıt bir kez test edildi. Tablodaki doğruluk, 1.735 kaydın tamamında doğru tahmin oranıdır.

| Tek kayıt yöntemi | Doğru | Doğruluk | Macro F1 |
|---|---:|---:|---:|
| Aşama 8, konuşmacı yönlerini çıkarma | 943 | %54,35 | 0,5357 |
| Wav2Vec + HuBERT + openSMILE, kontrol | 879 | %50,66 | 0,5026 |
| Wav2Vec + HuBERT + openSMILE, DANN | 910 | %52,45 | 0,5199 |
| emotion2vec+ Base, kontrol | 1.312 | %75,62 | 0,7514 |
| emotion2vec+ Base, DANN | 1.308 | %75,39 | 0,7490 |

GRL ilk özellik kümesinde 31 ek doğru tahmin sağladı. emotion2vec+ Base ile dört doğru tahmin kaybı görüldü. Bu küçük fark bir yöntemin istatistiksel üstünlüğünü göstermez. DANN ile önceki tek kayıt sonucuna göre 365 ek doğru ve 21,04 yüzde puanlık artış elde edildi. En büyük fark özellik kümesi değiştiğinde gözlendi.

| Test konuşmacısı | Kayıt | Kontrol doğru | DANN doğru | DANN doğruluğu |
|---|---:|---:|---:|---:|
| 1157 | 150 | 138 | 138 | %92,00 |
| 1234 | 328 | 217 | 215 | %65,55 |
| 1358 | 328 | 249 | 250 | %76,22 |
| 1984 | 328 | 242 | 242 | %73,78 |
| 6783 | 328 | 273 | 270 | %82,32 |
| 7895 | 273 | 193 | 193 | %70,70 |

DANN için kişi başına eşit ağırlıklı ortalama doğruluk %76,76 ve sınıflar arası ortalama duyarlılık %74,80 oldu. 1157 yalnızca kızgın ve üzgün örnekler içerir. Sakin sınıfı 408 kaydın 247’sinde doğru tahmin edildi. Sakin ve üzgün arasındaki iki yönlü karışmalar 427 hatanın 144’ünü oluşturdu.

### Dosyalar ve kontrol

Akustik deney runs/20261222-194315-dann-acoustic, emotion2vec deneyi runs/20261222-194545-dann-emotion2vec dizinindedir. Kontrol modellerini ayrıca saklamak ve kayıtlı dış tahminlerle karşılaştırmak için aşağıdaki ilk komut kullanılır. Tahmin komutunda control_full.pt veya model_full.pt seçilebilir. Her ikisi de yerel ONNX kodlayıcısına ihtiyaç duyar.

```sh
run=runs/20261222-194545-dann-emotion2vec
python3 dann_control.py "$run"
python3 dann_predict.py "$run/model_full.pt" kayit.wav
```
