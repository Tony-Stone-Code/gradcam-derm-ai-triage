# %% [markdown]
# # X-Skin — Stacking Ensemble (Meta-Learner)
#
# Instead of a simple weighted average, this script extracts the 7 class 
# probabilities from all 4 CNNs (yielding 28 features per image). 
# It then trains a Machine Learning classifier (Logistic Regression & Random Forest) 
# on these 28 features to learn non-linear relationships and correct 
# specific model confusions (like MEL vs NV).
#
# **Architecture**: VGG16 + ResNet50 + MobileNetV2 + EfficientNetB0 -> ML Classifier
# **Environment**: Kaggle

# %% Configuration
import os, warnings, json, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings('ignore')

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

IMG_SIZE = 224
BATCH_SIZE = 32
DATA_DIR = "/kaggle/input/skin-cancer-mnist-ham10000"
OUTPUT_DIR = "results_stacking"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATHS = {
    "VGG16":          "results_vgg16/vgg16_best.keras",
    "ResNet50":       "results_resnet50/resnet50_best.keras",
    "MobileNetV2":    "results_mobilenetv2/mobilenetv2_best.keras",
    "EfficientNetB0": "results_efficientnetb0/efficientnetb0_best.keras",
}

PREPROCESS_FNS = {
    "VGG16":          tf.keras.applications.vgg16.preprocess_input,
    "ResNet50":       tf.keras.applications.resnet50.preprocess_input,
    "MobileNetV2":    tf.keras.applications.mobilenet_v2.preprocess_input,
    "EfficientNetB0": tf.keras.applications.efficientnet.preprocess_input,
}

# %% Data Loading 
metadata_path = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
df = pd.read_csv(metadata_path)

def find_image_path(image_id):
    for subdir in ['HAM10000_images_part_1', 'HAM10000_images_part_2',
                    'ham10000_images_part_1', 'ham10000_images_part_2']:
        path = os.path.join(DATA_DIR, subdir, f"{image_id}.jpg")
        if os.path.exists(path):
            return path
    path = os.path.join(DATA_DIR, f"{image_id}.jpg")
    return path if os.path.exists(path) else None

df['image_path'] = df['image_id'].apply(find_image_path)
df = df.dropna(subset=['image_path'])

CLASSES = sorted(df['dx'].unique())
NUM_CLASSES = len(CLASSES)
print(f"Classes ({NUM_CLASSES}): {CLASSES}")

train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df['dx'], random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['dx'], random_state=SEED)
print(f"Val: {len(val_df)}, Test: {len(test_df)}")

# %% Load All Models
print(f"\n{'='*60}\nLoading trained models...\n{'='*60}")
models = {}
for name, path in MODEL_PATHS.items():
    if os.path.exists(path):
        models[name] = keras.models.load_model(path)
        print(f"  ✓ {name} loaded")
    else:
        print(f"  ✗ {name} missing")
if len(models) < 2:
    raise ValueError(f"Need at least 2 models for stacking.")
model_names = list(models.keys())

def get_predictions(model, dataframe, preprocess_fn):
    datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)
    gen = datagen.flow_from_dataframe(
        dataframe, x_col='image_path', y_col='dx',
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode='categorical', classes=CLASSES, shuffle=False)
    gen.reset()
    proba = model.predict(gen, verbose=0)
    return proba, gen.classes

# %% Feature Extraction (OOF Predictions)
print(f"\n{'='*60}\nPhase 1: Extracting Meta-Features from CNNs\n{'='*60}")
# We use the CNNs' probabilities on the Validation Set to train the Meta-Learner

val_probs, test_probs = [], []
y_val, y_test = None, None

for name in model_names:
    print(f"Extracting {name} features...")
    p_val, y_v = get_predictions(models[name], val_df, PREPROCESS_FNS[name])
    p_test, y_t = get_predictions(models[name], test_df, PREPROCESS_FNS[name])
    
    val_probs.append(p_val)
    test_probs.append(p_test)
    y_val, y_test = y_v, y_t

# Stack features horizontally to create matrix: (num_samples, 28)
X_val = np.hstack(val_probs)
X_test = np.hstack(test_probs)

feature_names = []
for m in model_names:
    for c in CLASSES:
        feature_names.append(f"{m}_{c}")

print(f"\nX_val shape: {X_val.shape} (28 features per image)")
print(f"X_test shape: {X_test.shape}")

# %% Train Meta-Learners
print(f"\n{'='*60}\nPhase 2: Training Meta-Learners\n{'='*60}")

# 1. Logistic Regression (Linear combination of log-odds)
meta_lr = LogisticRegression(max_iter=1000, random_state=SEED, class_weight='balanced')
meta_lr.fit(X_val, y_val)
lr_preds = meta_lr.predict(X_test)
lr_proba = meta_lr.predict_proba(X_test)

# 2. Random Forest (Non-linear, tree-based interactions)
meta_rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, class_weight='balanced')
meta_rf.fit(X_val, y_val)
rf_preds = meta_rf.predict(X_test)
rf_proba = meta_rf.predict_proba(X_test)

print("Meta-Learners trained.")

# Save meta-learners
with open(os.path.join(OUTPUT_DIR, 'meta_lr.pkl'), 'wb') as f:
    pickle.dump(meta_lr, f)
with open(os.path.join(OUTPUT_DIR, 'meta_rf.pkl'), 'wb') as f:
    pickle.dump(meta_rf, f)

# %% Evaluation
print(f"\n{'='*60}\nPhase 3: Evaluation\n{'='*60}")

results = {}

# Evaluate individual models
for i, name in enumerate(model_names):
    p = test_probs[i]
    pred = np.argmax(p, axis=1)
    results[name] = {
        'Accuracy': np.mean(pred == y_test),
        'Macro F1': f1_score(y_test, pred, average='macro')
    }

# Evaluate Meta-Learners
results['Meta: LogReg'] = {
    'Accuracy': np.mean(lr_preds == y_test),
    'Macro F1': f1_score(y_test, lr_preds, average='macro')
}
results['Meta: Random Forest'] = {
    'Accuracy': np.mean(rf_preds == y_test),
    'Macro F1': f1_score(y_test, rf_preds, average='macro')
}

res_df = pd.DataFrame(results).T.round(4)
print(res_df.to_string())

# Pick the best Meta-Learner for the confusion matrix & Grad-CAM
best_meta_name = 'Meta: Random Forest' if results['Meta: Random Forest']['Macro F1'] > results['Meta: LogReg']['Macro F1'] else 'Meta: LogReg'
best_preds = rf_preds if best_meta_name == 'Meta: Random Forest' else lr_preds
best_model_obj = meta_rf if best_meta_name == 'Meta: Random Forest' else meta_lr

print(f"\nUsing {best_meta_name} for downstream visualizations.")

# Detailed Report
print(f"\nClassification Report for {best_meta_name}:\n")
print(classification_report(y_test, best_preds, target_names=CLASSES, digits=4))

# Confusion Matrix
cm = confusion_matrix(y_test, best_preds)
cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, data, title, fmt in [(axes[0], cm, f'{best_meta_name} - CM', 'd'),
                             (axes[1], cm_norm, f'{best_meta_name} - Norm CM', '.2f')]:
    im = ax.imshow(data, cmap=plt.cm.Blues, vmin=0, vmax=(data.max() if fmt == 'd' else 1))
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
plt.savefig(os.path.join(OUTPUT_DIR, 'stacking_cm.png'), dpi=150)
plt.show()

# %% Grad-CAM & Feature Importance Visualization
print(f"\n{'='*60}\nGrad-CAM: Stacking Explanations\n{'='*60}")
# We visualize the CNN heatmaps, but label them with the Meta-Learner's prediction
# and the CNN's feature importance (derived from the Meta-Learner).

def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    for layer in model.layers:
        if hasattr(layer, 'layers'):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return sub.name
    return None

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    try:
        grad_model = Model(model.inputs, [model.get_layer(last_conv_layer_name).output, model.output])
    except ValueError:
        for layer in model.layers:
            if hasattr(layer, 'layers'):
                try:
                    conv_output = layer.get_layer(last_conv_layer_name).output
                    grad_model = Model(model.inputs, [conv_output, model.output])
                    break
                except ValueError:
                    continue
        else:
            return np.zeros((IMG_SIZE, IMG_SIZE))
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None: return np.zeros((IMG_SIZE, IMG_SIZE))
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

last_conv_layers = {name: find_last_conv_layer(model) for name, model in models.items()}

# Extract feature importances to show WHICH model the RF trusted
if hasattr(best_model_obj, 'feature_importances_'):
    importances = best_model_obj.feature_importances_
else:
    # Coefs for Logistic Regression
    importances = np.abs(best_model_obj.coef_).mean(axis=0)

model_importances = {}
for i, name in enumerate(model_names):
    # Sum the importances of the 7 probability features for this model
    model_importances[name] = sum(importances[i*7 : (i+1)*7])
# Normalize
total_imp = sum(model_importances.values())
model_importances = {k: v/total_imp for k, v in model_importances.items()}

# Sample one image per class from test set
sample_df = test_df.groupby('dx').first().reset_index()
n_samples = min(7, len(sample_df))
sample_df = sample_df.head(n_samples)

fig, axes = plt.subplots(n_samples, len(models) + 1, figsize=(4 * (len(models) + 1), 4 * n_samples))
if n_samples == 1: axes = axes[np.newaxis, :]

for row_idx, (_, row) in enumerate(sample_df.iterrows()):
    img = keras.utils.load_img(row['image_path'], target_size=(IMG_SIZE, IMG_SIZE))
    img_array = keras.utils.img_to_array(img)
    display_img = img_array.astype('uint8')
    true_class = row['dx']

    # Get predictions for this single image
    single_probs = []
    cnn_preds = {}
    for name in model_names:
        p = models[name].predict(PREPROCESS_FNS[name](np.expand_dims(img_array.copy(), 0)), verbose=0)[0]
        single_probs.append(p)
        cnn_preds[name] = CLASSES[np.argmax(p)]
    
    X_single = np.hstack(single_probs).reshape(1, -1)
    meta_pred_idx = best_model_obj.predict(X_single)[0]
    meta_class = CLASSES[meta_pred_idx]

    # Plot Original
    axes[row_idx, 0].imshow(display_img)
    color = 'green' if meta_class == true_class else 'red'
    axes[row_idx, 0].set_title(f'True: {true_class}\nMeta-Learner: {meta_class}', fontsize=11, fontweight='bold', color=color)
    axes[row_idx, 0].axis('off')

    # Plot Grad-CAMs
    for m_idx, name in enumerate(model_names):
        heatmap = make_gradcam_heatmap(
            PREPROCESS_FNS[name](np.expand_dims(img_array.copy(), 0)), 
            models[name], last_conv_layers[name], pred_index=meta_pred_idx)
        heatmap_resized = cv2.resize(np.uint8(255 * heatmap), (IMG_SIZE, IMG_SIZE))
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(display_img, 0.6, heatmap_color, 0.4, 0)
        
        c_pred = cnn_preds[name]
        imp = model_importances[name]
        
        axes[row_idx, m_idx + 1].imshow(overlay)
        axes[row_idx, m_idx + 1].set_title(f'{name}\nPred: {c_pred} | RF Imp: {imp:.2f}', fontsize=9)
        axes[row_idx, m_idx + 1].axis('off')

axes[0, 0].set_title('Original\n' + axes[0, 0].get_title(), fontsize=11, fontweight='bold')
plt.suptitle('Stacking Ensemble Grad-CAM Across All Classes\n(RF Imp = Model Feature Importance to the Meta-Learner)', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'stacking_gradcam.png'), dpi=150, bbox_inches='tight')
plt.show()

print(f"\nDone! Stacking results saved to {OUTPUT_DIR}/")
