import os
import librosa
import soundfile as sf
import numpy as np

# Klasör yolları
raw_folder = "data/raw/TurEV-DB"
processed_folder = "data/processed"

# Çıktı klasörü yoksa oluştur
os.makedirs(processed_folder, exist_ok=True)

def preprocess_audio(file_path, output_path):
    # 16 kHz olarak yükle
    audio, sr = librosa.load(file_path, sr=16000)
    # Sessizlikleri kırp
    audio_trimmed, _ = librosa.effects.trim(audio, top_db=20)
    # Normalizasyon
    if len(audio_trimmed) > 0:
        audio_normalized = audio_trimmed / np.max(np.abs(audio_trimmed))
    else:
        audio_normalized = audio_trimmed
    # Kaydet
    sf.write(output_path, audio_normalized, sr)

# Klasördeki tüm .wav dosyalarını dönüştür
if os.path.exists(raw_folder):
    files = [f for f in os.listdir(raw_folder) if f.endswith('.wav')]
    print(f"Toplam {len(files)} dosya bulundu. Ön işleme başlıyor...")
    
    for file_name in files:
        input_file = os.path.join(raw_folder, file_name)
        output_file = os.path.join(processed_folder, file_name)
        preprocess_audio(input_file, output_file)
        
    print("✅ Tüm dosyalar başarıyla 'data/processed' klasörüne temizlenerek aktarıldı!")
else:
    print(f"❌ Hata: {raw_folder} klasörü bulunamadı! Lütfen indirdiğin dosyaları buraya taşı.")