import os
import shutil
from sklearn.model_selection import train_test_split


# PATH 
BASE_DIR = "data/processed"

IMAGE_DIR = os.path.join(BASE_DIR, "images")
MASK_DIR = os.path.join(BASE_DIR, "masks")

OUT_DIR = "data/split"

# RESET FOLDER (BIAR TIDAK DOUBLE)
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)

# CREATE FOLDER STRUCTURE
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUT_DIR, split, "images"))
    os.makedirs(os.path.join(OUT_DIR, split, "masks"))

# LOAD FILE
images = sorted(os.listdir(IMAGE_DIR))
masks = sorted(os.listdir(MASK_DIR))

# VALIDASI
assert len(images) == len(masks), "❌ jumlah image dan mask tidak sama!"

print("Total data:", len(images))

# MATCHING (PAIR)
pairs = []

for img in images:
    if img in masks:
        pairs.append((img, img))
    else:
        print("⚠ Mask tidak ditemukan:", img)

print("Total pasangan:", len(pairs))

# SPLIT 80:10:10
train_pairs, temp_pairs = train_test_split(
    pairs,
    test_size=0.2,
    random_state=42
)

val_pairs, test_pairs = train_test_split(
    temp_pairs,
    test_size=0.5,
    random_state=42
)

print("\n===== HASIL SPLIT =====")
print("Train:", len(train_pairs))
print("Val  :", len(val_pairs))
print("Test :", len(test_pairs))

# COPY FILE FUNCTION
def copy_files(pairs, split):
    for img, mask in pairs:

        src_img = os.path.join(IMAGE_DIR, img)
        src_mask = os.path.join(MASK_DIR, mask)

        dst_img = os.path.join(OUT_DIR, split, "images", img)
        dst_mask = os.path.join(OUT_DIR, split, "masks", mask)

        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_mask, dst_mask)

copy_files(train_pairs, "train")
copy_files(val_pairs, "val")
copy_files(test_pairs, "test")

print("\n✅ Split dataset selesai!")
print("Lokasi:", OUT_DIR)