import os
import glob
import numpy as np
import nibabel as nib
import pydicom
from scipy.ndimage import zoom

# PATH
DICOM_DIR = "data/dataset3/DICOM"
NIFTI_DIR = "data/dataset3/NIfTI"

OUT_IMG = "data/processed/images"
OUT_MASK = "data/processed/masks"

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_MASK, exist_ok=True)

# CONFIG
TARGET_SIZE = (64, 64)

# MATCHING DATA
dicoms = sorted(glob.glob(os.path.join(DICOM_DIR, "*.dcm")))
masks = sorted(glob.glob(os.path.join(NIFTI_DIR, "*.nii.gz")))

mask_dict = {
    os.path.basename(m).replace("_mask.nii.gz", ""): m
    for m in masks
}

matched = []

for d in dicoms:
    uid = os.path.basename(d).replace(".dcm", "")
    if uid in mask_dict:
        matched.append((d, mask_dict[uid]))

print("Total matched:", len(matched))

# NORMALIZE DAN RESIZE
def normalize(img):
    return (img - img.min()) / (img.max() - img.min() + 1e-8)

def resize(img, size, order):
    zoom_factors = (
        size[0] / img.shape[0],
        size[1] / img.shape[1]
    )
    return zoom(img, zoom_factors, order=order)

# FIX AXIS 
def fix_axis(image, mask):

    if len(mask.shape) != 3:
        return None

    if mask.shape[0] == image.shape[0]:
        return mask

    elif mask.shape[2] == image.shape[0]:
        return np.transpose(mask, (2, 0, 1))

    elif mask.shape[1] == image.shape[0]:
        return np.transpose(mask, (1, 0, 2))

    else:
        return None

# ALIGN ORIENTATION (SIMPLE)
def align_orientation(image, mask):

    candidates = [
        mask,
        np.flip(mask, axis=1),
        np.flip(mask, axis=2),
        np.rot90(mask, 1, axes=(1,2)),
        np.rot90(mask, 2, axes=(1,2)),
        np.rot90(mask, 3, axes=(1,2)),
    ]

    best = mask
    best_score = -1

    for cand in candidates:
        if cand.shape != image.shape:
            continue

        score = np.sum((image > np.mean(image)) * (cand > 0))

        if score > best_score:
            best_score = score
            best = cand

    return best
# MAIN LOOP
count = 0
skipped = 0

for i, (d_path, m_path) in enumerate(matched):

    print(f"\nProcessing volume {i+1}/{len(matched)}")
    # LOAD DICOM
    try:
        dicom = pydicom.dcmread(d_path, force=True)
        image = dicom.pixel_array.astype(np.float32)
    except:
        print("❌ Error DICOM")
        skipped += 1
        continue
    # LOAD MASK
    try:
        mask = nib.load(m_path).get_fdata()
    except:
        print("❌ Error mask")
        skipped += 1
        continue
    # FIX AXIS PART 2
    mask = fix_axis(image, mask)

    if mask is None:
        print("❌ Skip (axis mismatch)")
        skipped += 1
        continue
    # VALIDASI SHAPE
    if image.shape != mask.shape:
        print("❌ Skip (shape mismatch)")
        skipped += 1
        continue
    # ALIGN ORIENTATION
    mask = align_orientation(image, mask)
    # NORMALIZE
    image = normalize(image)
    # SLICING 3D Ke 2D
    for z in range(image.shape[0]):

        img_slice = image[z]
        mask_slice = mask[z]

        # skip slice kosong
        if np.sum(mask_slice) == 0:
            continue
        # RESIZE
        img_slice = resize(img_slice, TARGET_SIZE, order=1)
        mask_slice = resize(mask_slice, TARGET_SIZE, order=0)
        # BINARIZE
        mask_slice = (mask_slice > 0.5).astype(np.float32)

        # SAVE
        name = os.path.basename(d_path).replace(".dcm", "")
        filename = f"{name}_slice{z}"

        np.save(os.path.join(OUT_IMG, filename + ".npy"), img_slice)
        np.save(os.path.join(OUT_MASK, filename + ".npy"), mask_slice)

        count += 1

    print("Volume selesai")
# SUMMARY
print("\n===== DONE =====")
print("Total slice tersimpan :", count)
print("Total volume skip     :", skipped)