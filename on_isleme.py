import os
import librosa
import soundfile as sf
import numpy as np

# Klasör yolları
raw_folder = "data/raw/TurEV-DB"
processed_folder = "data/processed"

os.makedirs(processed_folder, exist_ok=True)

def preprocess_audio(file_path, output_path):
    try:
        audio, sr = librosa.load(file_path, sr=16000)
        audio_trimmed, _ = librosa.effects.trim(audio, top_db=20)
        if len(audio_trimmed) > 0:
            audio_normalized = audio_trimmed / np.max(np.abs(audio_trimmed))
        else:
            audio_normalized = audio_trimmed
        sf.write(output_path, audio_normalized, sr)
        return True
    except Exception as e:
        print(f"⚠️ Hata ({file_path}): {e}")
        return False

print("🔍 TurEV-DB alt klasörleri taranıyor...")

total_found = 0
processed_count = 0

# os.walk ile Sound Source altındaki tüm klasörleri derinlemesine arıyoruz
for root, dirs, files in os.walk(raw_folder):
    wav_files = [f for f in files if f.endswith('.wav')]
    
    if len(wav_files) > 0:
        relative_path = os.path.relpath(root, raw_folder)
        print(f"📁 Klasör Keşfedildi: {relative_path} içinde {len(wav_files)} adet ses var.")
        total_found += len(wav_files)
        
        for file_name in wav_files:
            input_file = os.path.join(root, file_name)
            output_file = os.path.join(processed_folder, file_name)
            
            if preprocess_audio(input_file, output_file):
                processed_count += 1

print("\n--- 🏁 Ön İşleme Tamamlandı ---")
print(f"📊 Toplam Bulunan Ham Dosya: {total_found}")
print(f"✅ Başarıyla Temizlenen ve 'data/processed' içine Atılan: {processed_count}")