import glob
import os
import pydicom
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# LOAD FILE 
dicoms = sorted(glob.glob("data/dataset3/DICOM/*.dcm"))
masks = sorted(glob.glob("data/dataset3/NIfTI/*.nii.gz"))

print("Jumlah DICOM :", len(dicoms))
print("Jumlah Mask  :", len(masks))

# MATCHING
mask_dict = {
    os.path.basename(m).replace("_mask.nii.gz", ""): m
    for m in masks
}

matched = []

for d in dicoms:
    uid = os.path.basename(d).replace(".dcm", "")
    if uid in mask_dict:
        matched.append((d, mask_dict[uid]))

print("Jumlah pasangan data:", len(matched))

if len(matched) == 0:
    print("❌ Tidak ada pasangan data!")
    exit()

# AUTO ALIGN FUNCTION 
def auto_align(image, mask):

    candidates = []

    for k in range(4):
        rotated = np.rot90(mask, k=k, axes=(1,2))

        candidates.append(rotated)
        candidates.append(np.flip(rotated, axis=1))
        candidates.append(np.flip(rotated, axis=2))

    best_score = -1
    best_mask = mask

    for cand in candidates:
        if cand.shape != image.shape:
            continue

        score = np.sum((cand > 0) * (image > np.mean(image)))

        if score > best_score:
            best_score = score
            best_mask = cand

    return best_mask

# QA LOOP
empty_mask = 0
shape_mismatch = 0
valid_data = 0

for i, (d, m) in enumerate(matched):

    try:
        dicom = pydicom.dcmread(d, force=True)
        image = dicom.pixel_array.astype(np.float32)
    except:
        print("❌ Error baca DICOM:", d)
        continue

    try:
        mask = nib.load(m)
        mask_data = mask.get_fdata()
    except:
        print("❌ Error baca mask:", m)
        continue

    print("\n===== Data ke-", i+1, "=====")
    print("DICOM :", os.path.basename(d))
    print("Mask  :", os.path.basename(m))

    print("Shape DICOM:", image.shape)
    print("Shape Mask :", mask_data.shape)

    # TRANSPOSE
    if mask_data.shape != image.shape:
        mask_data = np.transpose(mask_data, (2, 0, 1))

    # AUTO ALIGN
    mask_data = auto_align(image, mask_data)

    # VALIDASI SHAPE (FINAL)
    if image.shape != mask_data.shape:
        print("❌ Skip data (shape mismatch):", os.path.basename(d))
        shape_mismatch += 1
        continue

    valid_data += 1

    # INTENSITY CHECK
    print("Pixel min/max:", image.min(), "/", image.max())
    print("Mask unique :", np.unique(mask_data))

    # MASK CHECK
    mask_pixels = np.sum(mask_data > 0)
    print("Jumlah pixel mask:", mask_pixels)

    if mask_pixels == 0:
        empty_mask += 1
        print("⚠ Mask kosong!")

# SUMMARY
print("\n===== SUMMARY =====")
print("Total pasangan       :", len(matched))
print("Data valid           :", valid_data)
print("Shape mismatch       :", shape_mismatch)
print("Mask kosong          :", empty_mask)

# VISUALISASI
dicom = pydicom.dcmread(matched[0][0], force=True)
image = dicom.pixel_array.astype(np.float32)

mask = nib.load(matched[0][1])
mask_data = mask.get_fdata()

if mask_data.shape != image.shape:
    mask_data = np.transpose(mask_data, (2, 0, 1))

mask_data = auto_align(image, mask_data)

slice_idx = image.shape[0] // 2

img_slice = image[slice_idx]
mask_slice = mask_data[slice_idx]

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img_slice, cmap="gray")
plt.title("DICOM")

plt.subplot(1,3,2)
plt.imshow(mask_slice, cmap="gray")
plt.title("Mask")

plt.subplot(1,3,3)
plt.imshow(img_slice, cmap="gray")
plt.imshow(mask_slice, alpha=0.4, cmap="Reds")
plt.title("Overlay")

plt.show()

# SAVE REPORT TXT 
with open("qa_report.txt", "w", encoding="utf-8") as f:

    f.write("===== QA REPORT =====\n\n")

    f.write(f"Total DICOM           : {len(dicoms)}\n")
    f.write(f"Total Mask            : {len(masks)}\n")
    f.write(f"Total pasangan        : {len(matched)}\n")
    f.write(f"Data valid            : {valid_data}\n\n")

    f.write(f"Shape mismatch        : {shape_mismatch}\n")
    f.write(f"Mask kosong           : {empty_mask}\n\n")

    f.write("===== KESIMPULAN =====\n")

    if shape_mismatch == 0 and empty_mask == 0:
        f.write("Dataset SIAP untuk training\n")
    else:
        f.write("Dataset PERLU perbaikan\n")

print("Report disimpan ke qa_report.txt")