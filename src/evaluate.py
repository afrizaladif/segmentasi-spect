import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from dataset import load_all_data

# SEED 
np.random.seed(42)
tf.random.set_seed(42)

# SETUP
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# LOAD MODEL
model_path = "models/unet5_fix.h5"  

model = tf.keras.models.load_model(
    model_path,
    compile=False
)

print("Model loaded!")

# LOAD DATA
X_train, Y_train, X_val, Y_val, X_test, Y_test = load_all_data()

# METRICS
def compute_metrics(y_true, y_pred):

    y_pred = (y_pred > 0.5).astype(np.float32)

    TP = np.sum(y_true * y_pred)
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))

    dice = (2 * TP) / (2 * TP + FP + FN + 1e-8)
    iou = TP / (TP + FP + FN + 1e-8)
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)

    return dice, iou, precision, recall

# EVALUATE TEST SET
dice_list = []
iou_list = []
precision_list = []
recall_list = []

for i in range(len(X_test)):

    img = X_test[i:i+1]
    gt  = Y_test[i]

    pred = model.predict(img, verbose=0)[0]

    d, iou, p, r = compute_metrics(gt, pred)

    dice_list.append(d)
    iou_list.append(iou)
    precision_list.append(p)
    recall_list.append(r)

# HASIL AKHIR
print("\n===== HASIL EVALUASI TEST =====")
print(f"Dice     : {np.mean(dice_list):.4f}")
print(f"IoU      : {np.mean(iou_list):.4f}")
print(f"Precision: {np.mean(precision_list):.4f}")
print(f"Recall   : {np.mean(recall_list):.4f}")

# VISUALISASI 
def visualize_sample(X, Y, model, num_samples=2):

    rng = np.random.default_rng(42)
    idxs = rng.choice(len(X), num_samples, replace=False)

    plt.figure(figsize=(10, 5))

    for i, idx in enumerate(idxs):

        img = X[idx]
        gt  = Y[idx]

        pred = model.predict(img[np.newaxis,...], verbose=0)[0]
        pred = (pred > 0.5).astype(np.float32)

        # IMAGE
        plt.subplot(num_samples, 4, i*4 + 1)
        plt.imshow(img.squeeze(), cmap='gray')
        plt.title("Image")
        plt.axis('off')

        # GT
        plt.subplot(num_samples, 4, i*4 + 2)
        plt.imshow(gt.squeeze(), cmap='gray')
        plt.title("GT")
        plt.axis('off')

        # PRED
        plt.subplot(num_samples, 4, i*4 + 3)
        plt.imshow(pred.squeeze(), cmap='gray')
        plt.title("Pred")
        plt.axis('off')

        # OVERLAY
        plt.subplot(num_samples, 4, i*4 + 4)
        plt.imshow(img.squeeze(), cmap='gray')
        plt.imshow(gt.squeeze(), alpha=0.3, cmap='Blues')   # GT
        plt.imshow(pred.squeeze(), alpha=0.3, cmap='Reds')  # Pred
        plt.title("Overlay")
        plt.axis('off')

    plt.tight_layout()
    plt.show()

# TAMPILKAN VISUAL
visualize_sample(X_test, Y_test, model, num_samples=2)