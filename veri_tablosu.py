import os
import pandas as pd

processed_folder = "data/processed"
raw_folder = "data/raw/TurEV-DB"

# Duyguları sayılara eşleyelim (Label Encoding)
emotion_mapping = {
    'Happy': 0,
    'Sad': 1,
    'Calm': 2,
    'Angry': 3
}

data_list = []

print("📊 Veri tablosu oluşturuluyor...")

# İlk taramadaki mantıkla orijinal yerleri üzerinden etiketleri buluyoruz
for root, dirs, files in os.walk(raw_folder):
    wav_files = [f for f in files if f.endswith('.wav')]
    
    # Klasör yolundan duygu adını yakala (Örn: Sound Source/Happy -> Happy)
    path_parts = root.split(os.sep)
    detected_emotion = None
    
    for emotion in emotion_mapping.keys():
        if emotion in path_parts:
            detected_emotion = emotion
            break
            
    if detected_emotion and len(wav_files) > 0:
        for file_name in wav_files:
            # processed klasöründeki yeni yerini referans veriyoruz
            processed_path = os.path.join(processed_folder, file_name)
            
            # Eğer dosya gerçekten processed içinde varsa listeye ekle
            if os.path.exists(processed_path):
                data_list.append({
                    'file_path': processed_path,
                    'emotion_name': detected_emotion,
                    'label': emotion_mapping[detected_emotion]
                })

# Pandas DataFrame oluştur ve CSV olarak kaydet
df = pd.DataFrame(data_list)
df.to_csv("data/dataset.csv", index=False)

print("\n--- 🏁 Tablo Hazırlandı ---")
print(f"✅ data/dataset.csv başarıyla oluşturuldu. Toplam Satır: {len(df)}")
print("\n📊 Duygu Dağılımı:")
print(df['emotion_name'].value_counts())