import os
import pandas as pd
import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from tqdm import tqdm

# 1. Mac M3 Pro (MPS) Cihaz Ayarı
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🚀 Kullanılan Cihaz: {device}")

# 2. OpenAI Whisper Türkçe destekli küçük modelini yükleme
model_name = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(model_name)
model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device)

# 3. dataset.csv dosyasını yükleme
df = pd.read_csv("data/dataset.csv")

# Eğer daha önce yarıda kaldıysa devam edebilmek için kontrol
if 'transcription' not in df.columns:
    df['transcription'] = ""

print("📝 Ses dosyaları metne dönüştürülüyor (ASR)... Bu işlem birkaç dakika sürebilir.")

# 4. Transkripsiyon Döngüsü
for idx, row in tqdm(df.iterrows(), total=len(df)):
    # Eğer zaten metin üretilmişse atla
    if pd.notna(row['transcription']) and row['transcription'] != "":
        continue
        
    file_path = row['file_path']
    
    if os.path.exists(file_path):
        try:
            # Sesi yükle (Zaten ön işlemede 16kHz yapmıştık)
            audio, sr = librosa.load(file_path, sr=16000)
            
            # Whisper için öznitelikleri çıkar
            input_features = processor(audio, sampling_rate=sr, return_tensors="pt").input_features.to(device)
            
            # Türkçe dil seçeneğiyle metin üret
            forced_decoder_ids = processor.get_decoder_prompt_ids(language="turkish", task="transcribe")
            predicted_ids = model.generate(input_features, forced_decoder_ids=forced_decoder_ids)
            
            # Çıktıyı metne dönüştür
            transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            # DataFrame'e kaydet
            df.at[idx, 'transcription'] = transcription
        except Exception as e:
            df.at[idx, 'transcription'] = "HATA"
            print(f"⚠️ Hata ({file_path}): {e}")

    # Her 100 dosyada bir CSV'yi güncelleyerek kaydet (Güvenlik önlemi)
    if idx % 100 == 0:
        df.to_csv("data/dataset.csv", index=False)

# Nihai kaydetme
df.to_csv("data/dataset.csv", index=False)
print("\n--- 🏁 Transkripsiyon Tamamlandı ---")
print("✅ Tüm metinler 'data/dataset.csv' içine başarıyla gömüldü!")