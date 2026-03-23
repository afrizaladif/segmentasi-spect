import os
import sys
from datetime import datetime
import tensorflow as tf
import pandas as pd
from tqdm import tqdm
from dataset import load_all_data

# SETUP
keras = tf.keras
layers = keras.layers
Model = keras.Model

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "3"

# SAVE PATH
os.makedirs("models", exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
best_model_path = f"models/unet_modelV5.h5"

# LOAD DATA
X_train, Y_train, X_val, Y_val, X_test, Y_test = load_all_data()

# AUGMENTATION
def augment(image, mask):

    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)

    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    image = tf.image.rot90(image, k)
    mask = tf.image.rot90(mask, k)

    return image, mask

# DATASET
def create_dataset(X, Y, batch_size=8, training=False):

    dataset = tf.data.Dataset.from_tensor_slices((X, Y))

    if training:
        dataset = dataset.map(
            lambda x, y: augment(x, y),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset

train_dataset = create_dataset(X_train, Y_train, training=True)
val_dataset   = create_dataset(X_val, Y_val, training=False)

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
    dice = dice_loss(y_true, y_pred)
    return 0.3 * bce + 0.7 * dice 

# MODEL
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    return x

def build_unet(input_shape=(64,64,1)):

    inputs = layers.Input(input_shape)

    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D()(c3)

    b = conv_block(p3, 256)

    u1 = layers.UpSampling2D()(b)
    u1 = layers.Concatenate()([u1, c3])
    c4 = conv_block(u1, 128)

    u2 = layers.UpSampling2D()(c4)
    u2 = layers.Concatenate()([u2, c2])
    c5 = conv_block(u2, 64)

    u3 = layers.UpSampling2D()(c5)
    u3 = layers.Concatenate()([u3, c1])
    c6 = conv_block(u3, 32)

    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c6)

    return Model(inputs, outputs)

model = build_unet()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss=bce_dice_loss,
    metrics=[dice_coef, iou, precision, recall]
)
reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_dice_coef',
    factor=0.5,
    patience=5,
    mode='max',
    verbose=1  
)

# CALLBACK 
class CleanProgressCallback(tf.keras.callbacks.Callback):

    def on_epoch_begin(self, epoch, logs=None):
        total_epochs = self.params['epochs']
        print(f"\n========== Epoch {epoch+1}/{total_epochs} ==========")
        self.pbar = tqdm(
            total=self.params['steps'],
            desc=f"Epoch {epoch+1}",
            leave=False,
            dynamic_ncols=True,
            position=0
        )

    def on_batch_end(self, batch, logs=None):
        self.pbar.update(1)

    def on_epoch_end(self, epoch, logs=None):
        self.pbar.close()
        sys.stdout.write('\r')
        sys.stdout.write('\033[K')
        sys.stdout.flush()
        print(
            f"[Epoch {epoch+1}] "
            f"Loss={logs.get('loss', 0):.4f} | "
            f"Dice={logs.get('val_dice_coef', 0):.4f} | "
            f"IoU={logs.get('val_iou', 0):.4f} | "
            f"Precision={logs.get('val_precision', 0):.4f} | "
            f"Recall={logs.get('val_recall', 0):.4f}"
        )
        
# SAVE BEST MODEL
checkpoint = keras.callbacks.ModelCheckpoint(
    filepath=best_model_path,
    monitor="val_dice_coef",
    mode="max",
    save_best_only=True,
    verbose=0 
)

progress_callback = CleanProgressCallback()

# TRAIN
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=100,
    callbacks=[checkpoint, progress_callback, reduce_lr],
    verbose=0
)

# FINAL RESULT
df = pd.DataFrame(history.history)

print("\n===== FINAL TRAINING RESULT =====")
print(df)