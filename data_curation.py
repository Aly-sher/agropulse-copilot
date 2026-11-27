"""
Data Acquisition & Curation Script for AgroPulse Phase 2.
Inspects raw datasets, handles missing values, and visualizes distributions.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path

# ==========================================
# 1. Tabular Data Curation (Soil & Crops)
# ==========================================
def curate_tabular_data() -> None:
    print("🔍 Curating Tabular Data (Crop Recommendation)...")
    csv_path = Path("data/raw/tabular/Crop_recommendation.csv")
    
    if not csv_path.exists():
        print("❌ Error: Crop_recommendation.csv not found. Please download it from Kaggle.")
        return

    df = pd.read_csv(csv_path)
    
    # Check for nulls
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print(f"⚠️ Found {null_counts.sum()} missing values. Dropping them...")
        df.dropna(inplace=True)
    else:
        print("✅ No missing values found in tabular data.")

    # Check for duplicates
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"⚠️ Found {duplicates} duplicate rows. Dropping them...")
        df.drop_duplicates(inplace=True)

    # Save the clean, curated data
    processed_path = Path("data/processed/crop_data_clean.csv")
    df.to_csv(processed_path, index=False)
    print(f"✅ Clean tabular data saved to {processed_path}")

    # Visualize Crop Distribution (Crucial for checking class imbalance)
    plt.figure(figsize=(10, 6))
    df['label'].value_counts().plot(kind='bar', color='skyblue')
    plt.title("Distribution of Crop Classes in Dataset")
    plt.xlabel("Crop Type")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("data/processed/crop_distribution.png")
    print("📊 Saved crop distribution chart to data/processed/crop_distribution.png")


# ==========================================
# 2. Vision Data Curation (PlantVillage)
# ==========================================
def curate_vision_data() -> None:
    print("\n🔍 Curating Vision Data (PlantVillage)...")
    vision_path = Path("data/raw/vision")
    
    if not vision_path.exists():
        print("❌ Error: PlantVillage 'train' folder not found. Please extract the Kaggle zip.")
        return

    classes = [d.name for d in vision_path.iterdir() if d.is_dir()]
    class_counts = {}
    
    total_images = 0
    for cls in classes:
        cls_path = vision_path / cls
        # Count image files (jpg, jpeg, png)
        count = len([f for f in cls_path.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
        class_counts[cls] = count
        total_images += count

    print(f"✅ Found {len(classes)} classes with a total of {total_images} images.")
    
    # Visualize Image Distribution
    plt.figure(figsize=(12, 6))
    plt.bar(class_counts.keys(), class_counts.values(), color='lightgreen')
    plt.title("Distribution of Images per Disease Class (Train Set)")
    plt.xlabel("Disease Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=90, fontsize=8)
    plt.tight_layout()
    plt.savefig("data/processed/vision_distribution.png")
    print("📊 Saved vision distribution chart to data/processed/vision_distribution.png")


if __name__ == "__main__":
    print("🚀 Starting AgroPulse Data Curation Pipeline...\n")
    curate_tabular_data()
    curate_vision_data()
    print("\n🎉 Data Curation Complete! Ready for Step 2: Model Training.")