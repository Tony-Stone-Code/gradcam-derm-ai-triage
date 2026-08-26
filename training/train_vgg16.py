# %% [markdown]
# # Skin Cancer Detection — VGG16 Training
# 
# HAM10000 dataset · 7-class classification · Transfer learning
# 
# **Best practices applied**: balanced class weights, focal loss,
# two-phase progressive fine-tuning, data augmentation, .keras format.
# 
# **Environment**: Kaggle (GPU accelerator)

# %% Configuration
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

warnings.filterwarnings('ignore')

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── Model-specific settings ──
MODEL_NAME = "vgg16"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 30
LR_PHASE1 = 1e-3
LR_PHASE2 = 5e-5           # Lower LR to prevent catastrophic forgetting
FINE_TUNE_AT = 11          # Unfreeze last 2 conv blocks of VGG16
OUTPUT_DIR = f"results_{MODEL_NAME}"

# Kaggle dataset path (adjust if needed)
DATA_DIR = "/kaggle/input/skin-cancer-mnist-ham10000"

# %% Data Loading
metadata_path = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
df = pd.read_csv(metadata_path)

def find_image_path(image_id):
    """Locate image file across possible subdirectory layouts."""
    for subdir in ['HAM10000_images_part_1', 'HAM10000_images_part_2',
                    'ham10000_images_part_1', 'ham10000_images_part_2']:
        path = os.path.join(DATA_DIR, subdir, f"{image_id}.jpg")
        if os.path.exists(path):
            return path
    # Fallback: flat directory
    path = os.path.join(DATA_DIR, f"{image_id}.jpg")
    return path if os.path.exists(path) else None

df['image_path'] = df['image_id'].apply(find_image_path)
df = df.dropna(subset=['image_path'])

CLASSES = sorted(df['dx'].unique())
NUM_CLASSES = len(CLASSES)
print(f"Classes ({NUM_CLASSES}): {CLASSES}")
print(f"\nClass distribution:\n{df['dx'].value_counts()}")

# %% Data Splitting + Oversampling + Class Weights
train_df, temp_df = train_test_split(
    df, test_size=0.2, stratify=df['dx'], random_state=SEED)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df['dx'], random_state=SEED)
print(f"\nBefore oversampling — Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# Oversample minority classes to 50% of majority class count
max_count = train_df['dx'].value_counts().max()
target_count = max_count // 2

oversampled_dfs = []
for cls in CLASSES:
    cls_df = train_df[train_df['dx'] == cls]
    if len(cls_df) < target_count:
        n_repeats = (target_count // len(cls_df)) + 1
        cls_df = pd.concat([cls_df] * n_repeats, ignore_index=True).head(target_count)
    oversampled_dfs.append(cls_df)

train_df = pd.concat(oversampled_dfs, ignore_index=True).sample(frac=1, random_state=SEED)
print(f"After oversampling  — Train: {len(train_df)}")
print(f"New class distribution:\n{train_df['dx'].value_counts()}")

# Sqrt-dampened class weights
class_weights = compute_class_weight(
    'balanced', classes=np.array(CLASSES), y=train_df['dx'].values)
class_weights = np.sqrt(class_weights)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}
print(f"\nClass weights (sqrt-dampened):\n{class_weight_dict}")

# %% Data Generators
preprocess_fn = tf.keras.applications.vgg16.preprocess_input

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_fn,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest',
    brightness_range=[0.8, 1.2])

val_test_datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)

train_gen = train_datagen.flow_from_dataframe(
    train_df, x_col='image_path', y_col='dx',
    target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode='categorical', classes=CLASSES, shuffle=True, seed=SEED)

val_gen = val_test_datagen.flow_from_dataframe(
    val_df, x_col='image_path', y_col='dx',
    target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode='categorical', classes=CLASSES, shuffle=False)

test_gen = val_test_datagen.flow_from_dataframe(
    test_df, x_col='image_path', y_col='dx',
    target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode='categorical', classes=CLASSES, shuffle=False)

# %% Build Model
def build_model():
    base = tf.keras.applications.VGG16(
        include_top=False, weights='imagenet',
        input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    return Model(inputs=base.input, outputs=out), base

model, base_model = build_model()
model.summary()

# %% Phase 1 — Feature Extraction (head only)
os.makedirs(OUTPUT_DIR, exist_ok=True)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR_PHASE1),
    loss=keras.losses.CategoricalFocalCrossentropy(alpha=0.25, gamma=1.5),
    metrics=['accuracy'])

callbacks_p1 = [
    keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=7,
                                  restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5,
                                      patience=4, verbose=1)]

print(f"\n{'='*60}\nPhase 1: Training head — {MODEL_NAME.upper()}\n{'='*60}")
history_p1 = model.fit(
    train_gen, validation_data=val_gen,
    epochs=EPOCHS_PHASE1, class_weight=class_weight_dict,
    callbacks=callbacks_p1, verbose=1)

# %% Phase 2 — Fine-tuning
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR_PHASE2),
    loss=keras.losses.CategoricalFocalCrossentropy(alpha=0.25, gamma=1.5),
    metrics=['accuracy'])

ckpt_path = os.path.join(OUTPUT_DIR, f"{MODEL_NAME}_best.keras")
callbacks_p2 = [
    keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=7,
                                  restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5,
                                      patience=4, min_lr=1e-7, verbose=1),
    keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_accuracy',
                                    save_best_only=True, verbose=1)]

print(f"\n{'='*60}\nPhase 2: Fine-tuning from layer {FINE_TUNE_AT} — {MODEL_NAME.upper()}\n{'='*60}")
history_p2 = model.fit(
    train_gen, validation_data=val_gen,
    epochs=EPOCHS_PHASE2, class_weight=class_weight_dict,
    callbacks=callbacks_p2, verbose=1)

# %% Evaluation
test_gen.reset()
y_pred_proba = model.predict(test_gen)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = test_gen.classes

report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
print(f"\n{'='*60}\nClassification Report — {MODEL_NAME.upper()}\n{'='*60}\n{report}")

# ── Confusion matrices ──
cm = confusion_matrix(y_true, y_pred)
cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, data, title, fmt in [
    (axes[0], cm,      f'{MODEL_NAME.upper()} — CM',            'd'),
    (axes[1], cm_norm, f'{MODEL_NAME.upper()} — Normalized CM', '.2f')]:
    im = ax.imshow(data, cmap=plt.cm.Blues,
                   vmin=0, vmax=(data.max() if fmt == 'd' else 1))
    ax.set(title=title, xlabel='Predicted', ylabel='True',
           xticks=range(NUM_CLASSES), yticks=range(NUM_CLASSES))
    ax.set_xticklabels(CLASSES, rotation=45, ha='right')
    ax.set_yticklabels(CLASSES)
    fig.colorbar(im, ax=ax)
    thresh = data.max() / 2.0 if fmt == 'd' else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, format(data[i, j], fmt), ha='center', va='center',
                    color='white' if data[i, j] > thresh else 'black')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f'{MODEL_NAME}_cm.png'), dpi=150)
plt.show()

# ── ROC curves ──
y_true_bin = label_binarize(y_true, classes=range(NUM_CLASSES))
fig, ax = plt.subplots(figsize=(10, 8))
for i, cls in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
    ax.plot(fpr, tpr, label=f'{cls} (AUC={auc(fpr, tpr):.3f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set(xlabel='FPR', ylabel='TPR', title=f'{MODEL_NAME.upper()} — ROC Curves')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f'{MODEL_NAME}_roc.png'), dpi=150)
plt.show()

# ── Training curves ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for hist, phase in [(history_p1, 'P1'), (history_p2, 'P2')]:
    axes[0].plot(hist.history['accuracy'],     label=f'{phase} train')
    axes[0].plot(hist.history['val_accuracy'],  label=f'{phase} val')
    axes[1].plot(hist.history['loss'],          label=f'{phase} train')
    axes[1].plot(hist.history['val_loss'],       label=f'{phase} val')
axes[0].set(title='Accuracy', xlabel='Epoch'); axes[0].legend()
axes[1].set(title='Loss',     xlabel='Epoch'); axes[1].legend()
plt.suptitle(f'{MODEL_NAME.upper()} Training Curves')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f'{MODEL_NAME}_curves.png'), dpi=150)
plt.show()

# %% Grad-CAM Visualization
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = Model(model.inputs,
                       [model.get_layer(last_conv_layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

# Find last conv layer name
last_conv = None
for layer in reversed(base_model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv = layer.name
        break
print(f"Grad-CAM target layer: {last_conv}")

# Sample images for Grad-CAM
n_samples = min(7, len(test_df))
sample_df = test_df.groupby('dx').first().reset_index().head(n_samples)

if last_conv:
    fig, axes = plt.subplots(2, n_samples, figsize=(3 * n_samples, 6))
    for idx, (_, row) in enumerate(sample_df.iterrows()):
        img = keras.utils.load_img(row['image_path'], target_size=(IMG_SIZE, IMG_SIZE))
        img_array = keras.utils.img_to_array(img)
        display_img = img_array.astype('uint8')
        img_processed = preprocess_fn(np.expand_dims(img_array.copy(), 0))

        heatmap = make_gradcam_heatmap(img_processed, model, last_conv)
        heatmap_resized = np.uint8(255 * heatmap)
        import cv2
        heatmap_resized = cv2.resize(heatmap_resized, (IMG_SIZE, IMG_SIZE))
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(display_img.astype('uint8'), 0.6,
                                   heatmap_color, 0.4, 0)

        pred = CLASSES[np.argmax(model.predict(img_processed, verbose=0))]
        axes[0, idx].imshow(display_img.astype('uint8'))
        axes[0, idx].set_title(f'True: {row["dx"]}', fontsize=9)
        axes[0, idx].axis('off')
        axes[1, idx].imshow(overlay)
        axes[1, idx].set_title(f'Pred: {pred}', fontsize=9)
        axes[1, idx].axis('off')
    plt.suptitle(f'{MODEL_NAME.upper()} — Grad-CAM')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'{MODEL_NAME}_gradcam.png'), dpi=150)
    plt.show()

# %% Save final model
final_path = os.path.join(OUTPUT_DIR, f"{MODEL_NAME}_final.keras")
model.save(final_path)
print(f"\nModel saved to {final_path}")
print("Done!")
