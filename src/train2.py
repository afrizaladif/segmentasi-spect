import os
import tensorflow as tf
import numpy as np
import pandas as pd
from dataset import load_all_data

# SETUP
os.makedirs("models", exist_ok=True)

np.random.seed(42)
tf.random.set_seed(42)

keras = tf.keras
layers = keras.layers
Model = keras.Model

# LOAD DATA
X_train, Y_train, X_val, Y_val, X_test, Y_test = load_all_data()

# DATASET PIPELINE
def create_dataset(X, Y, batch_size=8):
    dataset = tf.data.Dataset.from_tensor_slices((X, Y))
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

train_dataset = create_dataset(X_train, Y_train)
val_dataset   = create_dataset(X_val, Y_val)

# METRICS
def dice_coef(y_true, y_pred):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    y_pred = tf.cast(y_pred > 0.5, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)
    return (2. * intersection + 1e-7) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + 1e-7
    )

def iou(y_true, y_pred):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    y_pred = tf.cast(y_pred > 0.5, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection

    return (intersection + 1e-7) / (union + 1e-7)

def precision(y_true, y_pred):
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    tp = tf.reduce_sum(y_true * y_pred)
    fp = tf.reduce_sum((1 - y_true) * y_pred)
    return (tp + 1e-7) / (tp + fp + 1e-7)

def recall(y_true, y_pred):
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    tp = tf.reduce_sum(y_true * y_pred)
    fn = tf.reduce_sum(y_true * (1 - y_pred))
    return (tp + 1e-7) / (tp + fn + 1e-7)

# LOSS
def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d = dice_loss(y_true, y_pred)
    return 0.3 * bce + 0.7 * d 

# LOAD MODEL LAMA 
model_path = "models/unet_modelV7.h5"

model = tf.keras.models.load_model(
    model_path,
    compile=False
)

print("Model lama berhasil di-load!")

# COMPILE ULANG (LR KECIL)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),  # 🔥 penting
    loss=bce_dice_loss,
    metrics=[dice_coef, iou, precision, recall]
)

# CALLBACKS
checkpoint = keras.callbacks.ModelCheckpoint(
    "models/unet7.h5",
    monitor="val_dice_coef",
    mode="max",
    save_best_only=True,
    verbose=1
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_dice_coef',
    factor=0.5,
    patience=5,
    mode='max',
    verbose=1
)

early_stop = keras.callbacks.EarlyStopping(
    monitor='val_dice_coef',
    patience=10,
    mode='max',
    restore_best_weights=True
)

callbacks = [checkpoint, reduce_lr, early_stop]

# TRAIN (FINE-TUNING)
EPOCHS = 20  

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# TABEL HASIL
df = pd.DataFrame(history.history)

print("\n===== HASIL FINE-TUNING =====")
print(df.to_string(index=False))