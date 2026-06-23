import os
import pandas as pd

extracted_csv_folder = "data/raw/TurEV-DB/Extracted CSV"

if os.path.exists(extracted_csv_folder):
    csv_files = [f for f in os.listdir(extracted_csv_folder) if f.endswith('.csv')]
    print(f"📁 Extracted CSV klasöründe bulunan dosyalar: {csv_files}")
    
    if csv_files:
        # İlk bulunan CSV dosyasını örnek olarak açıp sütunlarına bakalım
        ornek_df = pd.read_csv(os.path.join(extracted_csv_folder, csv_files[0]))
        print("\n📊 CSV dosyasının ilk 3 satırı ve sütun yapısı:")
        print(ornek_df.head(3))
else:
    print("❌ Extracted CSV klasörü bulunamadı veya yolu farklı.")