import os
import numpy as np

def load_data(image_dir, mask_dir):
    images = sorted(os.listdir(image_dir))

    X = []
    Y = []

    for img_name in images:
        img_path = os.path.join(image_dir, img_name)
        mask_path = os.path.join(mask_dir, img_name)

        if not os.path.exists(mask_path):
            continue

        try:
            img = np.load(img_path)
            mask = np.load(mask_path)
        except:
            continue

        # tambah channel → (H,W) → (H,W,1)
        img = np.expand_dims(img, axis=-1)
        mask = np.expand_dims(mask, axis=-1)

        X.append(img)
        Y.append(mask)

    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


def load_all_data(base_path="data/split"):
    X_train, Y_train = load_data(
        os.path.join(base_path, "train", "images"),
        os.path.join(base_path, "train", "masks")
    )

    X_val, Y_val = load_data(
        os.path.join(base_path, "val", "images"),
        os.path.join(base_path, "val", "masks")
    )

    X_test, Y_test = load_data(
        os.path.join(base_path, "test", "images"),
        os.path.join(base_path, "test", "masks")
    )

    return X_train, Y_train, X_val, Y_val, X_test, Y_test