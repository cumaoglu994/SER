# Emotion2Vec+ Base ince ayarı ve konuşmacı bağımsız Stacking

## Bulgular

TurEV-DB'de her konuşmacı bir kez tamamen dışarıda tutularak 1.735 kayıt değerlendirildi. Bir tahmin için tek kayıt yeterlidir. En iyi yeni Stacking sonucu 1.336 doğru (%77,00) ve 0,7683 Macro F1 oldu. Önceki hibrit model 1.345 doğruyla (%77,52) önde kaldı. %80'i aşmak için en az 1.389 doğru gerekiyor.

| Yöntem | Doğru | Doğruluk | Macro F1 |
|---|---:|---:|---:|
| Önceki Base + Large + HuBERT hibriti | 1.345 | %77,52 | 0,7724 |
| Yalnız sabit Base, eğitilen başlık | 1.321 | %76,14 | 0,7563 |
| Yalnız ince ayarlı Base | 1.318 | %75,97 | 0,7542 |
| Hibrit + sabit Base | 1.335 | %76,95 | 0,7679 |
| Hibrit + ince ayarlı Base | 1.336 | %77,00 | 0,7683 |
| Geniş Stacking, sabit Base | 1.315 | %75,79 | 0,7553 |
| Geniş Stacking, ince ayarlı Base | 1.317 | %75,91 | 0,7564 |
| Geniş Stacking, RBF-SVM | 1.318 | %75,97 | 0,7578 |
| Ek akustik modellerle sınıfa göre ağırlıklandırma | 1.318 | %75,97 | 0,7576 |

İnce ayar tek başına üç doğru kaybına, iki modelli Stacking içinde bir ek doğruya yol açtı. Bu farklar tutarlı bir üstünlük göstermiyor. Önceki hibrit modelin yerine yeni modeli geçirmek için kanıt yok. Aynı dış katların önceki geliştirme aşamalarında kullanılmış olması, altı kişiyle sınırlı veri ve ön eğitim kaynaklarında olası örtüşmenin doğrulanmamış olması genelleme iddialarını sınırlar.

| Konuşmacı | Kayıt | Önceki hibrit doğru | İki modelli Stacking doğru |
|---|---:|---:|---:|
| 1157 | 150 | 144 | 139 |
| 1234 | 328 | 234 | 228 |
| 1358 | 328 | 246 | 245 |
| 1984 | 328 | 255 | 256 |
| 6783 | 328 | 268 | 271 |
| 7895 | 273 | 198 | 197 |

## Yöntem

[Emotion2Vec+ Base ONNX](https://huggingface.co/pankotaro/emotion2vec-plus-base-onnx) kodlayıcısının son bloğunda FC2 girdisi ve artık bağlantı toplamı saklandı. İlk on özel konum çıkarıldı. Sabit ağırlıkların katkısı bu toplamda korunur. Son FC2 izdüşümüne rank 8, alfa 16 LoRA eklendi ve son LayerNorm ağırlıkları ile sınıflandırma başlığı eğitildi. Bu kısmi ince ayar 30.720 LoRA ve 1.536 LayerNorm parametresi içerir. Eğitim öncesi 32 kayıtta özgün temsille karşılaştırma yapıldı. Zaman ortalaması ve standart sapmasından 1.536 özellik çıkarıldı. Sabit kontrol kolu aynı başlık, başlangıç, maskeleme ve örnek sırasıyla eğitildi. AdamW ile sekiz dönem, tohum 42 ve kosinüs öğrenme oranı kullanıldı.

Her dış turda kalan beş konuşmacının her biri ayrıca iç doğrulama için dışarıda tutuldu. Üst model eğitiminde her kayıt için hem dış hem iç konuşmacıyı görmemiş dört kişilik eğitimden gelen skorlar kullanıldı. Otuz iç tur, simetri sayesinde 15 ayrı eğitim kümesiyle hesaplandı. Dış test için beş kişilik eğitimlerden gelen skorlar kullanıldı. Önceki hibritin altı dış kat modeli yeniden yüklendi ve tahminleri doğrulandı. İç eğitimleri baştan çalıştırıldı.

İki modelli Stacking, hibritin dört log olasılığı ve ince ayarlı Base'in dört sınıf skorunu StandardScaler ve lojistik regresyonla (C=0,03) birleştirir. Geniş sürüm SVC, ExtraTrees ve üç katmandan çekirdek ridge tahminlerini ekler. RBF-SVM kontrolü C=2 kullanır. Ek ağırlıklandırma deneyi, yedinci aşamadaki aynı konuşmacı ayrımlarının akustik skorlarını da kullanır. Üst modelin tüm öğrenilen dönüşümleri dış eğitim kayıtlarına aittir.

## Dosyalar ve yeniden üretim

SER dizininde önceki model önbellekleri ve requirements-stage10.txt ortamı gerekir. Kayıtlı deney runs/20261222-stage11 altındadır. predictions.csv içindeki stack_small sütunu en başarılı yeni Stacking sürümüdür. weighted.csv ek ağırlıklandırma deneyi içindir. speakers.csv doğru sayılarını içerir. Kullanım için tüm veride öğrenilen base_full.pt, meta_full.joblib ve onuncu aşamanın hybrid_full.pt dosyaları ile sabit kodlayıcılar birlikte gereklidir. Bu tam veri dosyaları LOSO başarısı için kullanılmadı.

```sh
.venv/bin/python stage11_features.py
run=runs/stage11-yeni
mkdir -p "$run"
python3 stage11_hybrid.py "$run"
python3 stage11_tune.py "$run"
python3 stage11_experts.py "$run"
python3 stage11.py "$run"
python3 stage11_weighted.py "$run"
.venv/bin/python stage11_predict.py "$run" kayit.wav
```

Hazır deney için `.venv/bin/python -m unittest -v test_stage11` çalıştırılabilir. Kontroller kat ayrımlarını, ince ayarlı katmanları, yeniden hesaplanan ölçütleri ve tek bir 16 kHz mono kayıtla tahmini kapsar.
