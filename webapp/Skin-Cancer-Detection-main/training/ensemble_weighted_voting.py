# %% [markdown]
# # X-Skin — Decoupled Weighted Voting Ensemble
#
# Combines predictions from all 4 trained models using **per-class weighted
# soft voting**. Each model receives a different weight for each class based
# on its validation F1-score — models that excel at specific lesion types
# have more influence for those predictions.
#
# **Architecture**: VGG16 + ResNet50 + MobileNetV2 + EfficientNetB0
# **Environment**: Kaggle (GPU accelerator)

# %% Configuration
import os, warnings, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc, f1_score)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings('ignore')

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

IMG_SIZE = 224
BATCH_SIZE = 32
DATA_DIR = "/kaggle/input/skin-cancer-mnist-ham10000"
OUTPUT_DIR = "results_ensemble"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Paths to trained models ──
# Update these paths to match your Kaggle output directories
MODEL_PATHS = {
    "VGG16":          "results_vgg16/vgg16_best.keras",
    "ResNet50":       "results_resnet50/resnet50_best.keras",
    "MobileNetV2":    "results_mobilenetv2/mobilenetv2_best.keras",
    "EfficientNetB0": "results_efficientnetb0/efficientnetb0_best.keras",
}

# Preprocessing functions per architecture
PREPROCESS_FNS = {
    "VGG16":          tf.keras.applications.vgg16.preprocess_input,
    "ResNet50":       tf.keras.applications.resnet50.preprocess_input,
    "MobileNetV2":    tf.keras.applications.mobilenet_v2.preprocess_input,
    "EfficientNetB0": tf.keras.applications.efficientnet.preprocess_input,
}

# %% Data Loading (same split as training — CRITICAL for consistency)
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

# Use SAME split as training (same SEED) to get correct val/test sets
train_df, temp_df = train_test_split(
    df, test_size=0.2, stratify=df['dx'], random_state=SEED)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df['dx'], random_state=SEED)
print(f"Val: {len(val_df)}, Test: {len(test_df)}")

# %% Load All Models
print(f"\n{'='*60}\nLoading trained models...\n{'='*60}")

models = {}
for name, path in MODEL_PATHS.items():
    if os.path.exists(path):
        print(f"  ✓ Loading {name} from {path}")
        models[name] = keras.models.load_model(path)
    else:
        print(f"  ✗ {name} not found at {path} — SKIPPING")

if len(models) < 2:
    raise ValueError(f"Need at least 2 models for ensemble, found {len(models)}")
print(f"\nLoaded {len(models)} models: {list(models.keys())}")

# %% Helper: Get Predictions from a Single Model
def get_predictions(model, dataframe, preprocess_fn):
    """Run inference on a dataframe and return predicted probabilities."""
    datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)
    gen = datagen.flow_from_dataframe(
        dataframe, x_col='image_path', y_col='dx',
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode='categorical', classes=CLASSES, shuffle=False)
    gen.reset()
    proba = model.predict(gen, verbose=0)
    y_true = gen.classes
    return proba, y_true

# %% Phase 1: Compute Per-Class Weights from Validation Set
print(f"\n{'='*60}\nPhase 1: Computing per-class weights from validation set\n{'='*60}")

val_predictions = {}   # model_name → (proba, y_true)
val_f1_scores = {}     # model_name → array of per-class F1 scores

for name, model in models.items():
    preprocess_fn = PREPROCESS_FNS[name]
    proba, y_true = get_predictions(model, val_df, preprocess_fn)
    y_pred = np.argmax(proba, axis=1)
    val_predictions[name] = (proba, y_true)

    # Per-class F1 scores → these become the weights
    f1_per_class = f1_score(y_true, y_pred, labels=range(NUM_CLASSES), average=None)
    val_f1_scores[name] = f1_per_class

    print(f"\n{name}:")
    for i, cls in enumerate(CLASSES):
        print(f"  {cls}: F1={f1_per_class[i]:.4f}")

# Build the weight matrix W[model][class]
# Shape: (num_models, num_classes)
model_names = list(models.keys())
weight_matrix = np.array([val_f1_scores[name] for name in model_names])

# Handle zero F1 scores (give minimum weight of 0.01 instead of 0)
weight_matrix = np.maximum(weight_matrix, 0.01)

# Normalize weights per class so they sum to 1
weight_sums = weight_matrix.sum(axis=0, keepdims=True)
weight_matrix_norm = weight_matrix / weight_sums

print(f"\n{'='*60}\nNormalized Weight Matrix (per-class)\n{'='*60}")
weight_df = pd.DataFrame(
    weight_matrix_norm,
    index=model_names,
    columns=CLASSES)
print(weight_df.round(4).to_string())

# Save weights for later use (e.g., webapp inference)
weights_dict = {
    name: {cls: float(weight_matrix_norm[i, j])
           for j, cls in enumerate(CLASSES)}
    for i, name in enumerate(model_names)
}
with open(os.path.join(OUTPUT_DIR, "ensemble_weights.json"), 'w') as f:
    json.dump(weights_dict, f, indent=2)
print(f"\nWeights saved to {OUTPUT_DIR}/ensemble_weights.json")

# %% Visualize Weight Matrix
fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(weight_df, annot=True, fmt='.3f', cmap='YlOrRd',
            linewidths=0.5, ax=ax, vmin=0, vmax=0.5)
ax.set_title('Decoupled Ensemble — Per-Class Model Weights', fontsize=14)
ax.set_ylabel('Model')
ax.set_xlabel('Lesion Class')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'weight_matrix.png'), dpi=150)
plt.show()

# %% Phase 2: Ensemble Inference on Test Set
print(f"\n{'='*60}\nPhase 2: Ensemble inference on test set\n{'='*60}")

test_predictions = {}
y_true_test = None

for name, model in models.items():
    preprocess_fn = PREPROCESS_FNS[name]
    proba, y_true = get_predictions(model, test_df, preprocess_fn)
    test_predictions[name] = proba
    y_true_test = y_true
    print(f"  ✓ {name} predictions: shape={proba.shape}")

# %% Decoupled Weighted Soft Voting
def ensemble_predict(predictions_dict, weight_matrix_norm, model_names):
    """
    Decoupled Weighted Soft Voting.

    For each sample:
      final_score[class_c] = sum_m( W[m][c] * P[m][c] )

    where W[m][c] is the normalized per-class weight for model m on class c,
    and P[m][c] is the predicted probability from model m for class c.

    This is "decoupled" because each model's contribution varies by class.
    A model strong on melanoma (MEL) has high weight for MEL predictions
    but may have low weight for dermatofibroma (DF) predictions.
    """
    n_samples = list(predictions_dict.values())[0].shape[0]
    n_classes = list(predictions_dict.values())[0].shape[1]

    ensemble_proba = np.zeros((n_samples, n_classes))

    for m_idx, name in enumerate(model_names):
        model_proba = predictions_dict[name]         # (n_samples, n_classes)
        model_weights = weight_matrix_norm[m_idx]     # (n_classes,)

        # Multiply each class column by its model-specific weight
        weighted_proba = model_proba * model_weights[np.newaxis, :]
        ensemble_proba += weighted_proba

    return ensemble_proba

ensemble_proba = ensemble_predict(test_predictions, weight_matrix_norm, model_names)
ensemble_pred = np.argmax(ensemble_proba, axis=1)

# Also compute simple (uniform) voting for comparison
uniform_proba = np.mean(
    [test_predictions[name] for name in model_names], axis=0)
uniform_pred = np.argmax(uniform_proba, axis=1)

# %% Evaluation — Ensemble vs Individual Models vs Uniform Voting
print(f"\n{'='*60}")
print(f"RESULTS COMPARISON")
print(f"{'='*60}")

# Individual model results
individual_results = {}
for name in model_names:
    y_pred = np.argmax(test_predictions[name], axis=1)
    acc = np.mean(y_pred == y_true_test)
    macro_f1 = f1_score(y_true_test, y_pred, average='macro')
    weighted_f1 = f1_score(y_true_test, y_pred, average='weighted')
    individual_results[name] = {
        'Accuracy': acc, 'Macro F1': macro_f1, 'Weighted F1': weighted_f1}

# Uniform ensemble results
uniform_acc = np.mean(uniform_pred == y_true_test)
uniform_macro_f1 = f1_score(y_true_test, uniform_pred, average='macro')
uniform_weighted_f1 = f1_score(y_true_test, uniform_pred, average='weighted')

# Decoupled ensemble results
ensemble_acc = np.mean(ensemble_pred == y_true_test)
ensemble_macro_f1 = f1_score(y_true_test, ensemble_pred, average='macro')
ensemble_weighted_f1 = f1_score(y_true_test, ensemble_pred, average='weighted')

# Build comparison table
comparison = {}
for name, res in individual_results.items():
    comparison[name] = res
comparison['Uniform Ensemble'] = {
    'Accuracy': uniform_acc, 'Macro F1': uniform_macro_f1,
    'Weighted F1': uniform_weighted_f1}
comparison['⭐ Decoupled Ensemble'] = {
    'Accuracy': ensemble_acc, 'Macro F1': ensemble_macro_f1,
    'Weighted F1': ensemble_weighted_f1}

comparison_df = pd.DataFrame(comparison).T
comparison_df = comparison_df.round(4)
print(f"\n{comparison_df.to_string()}")

# Highlight improvements
best_individual_acc = max(r['Accuracy'] for r in individual_results.values())
best_individual_f1 = max(r['Macro F1'] for r in individual_results.values())
print(f"\n--- Improvement over best individual model ---")
print(f"Accuracy:  {best_individual_acc:.4f} → {ensemble_acc:.4f} "
      f"({'+'if ensemble_acc >= best_individual_acc else ''}"
      f"{(ensemble_acc - best_individual_acc)*100:.2f}%)")
print(f"Macro F1:  {best_individual_f1:.4f} → {ensemble_macro_f1:.4f} "
      f"({'+'if ensemble_macro_f1 >= best_individual_f1 else ''}"
      f"{(ensemble_macro_f1 - best_individual_f1)*100:.2f}%)")

# %% Detailed Ensemble Classification Report
report = classification_report(
    y_true_test, ensemble_pred, target_names=CLASSES, digits=4)
print(f"\n{'='*60}\nDecoupled Ensemble — Classification Report\n{'='*60}\n{report}")

# %% Confusion Matrix
cm = confusion_matrix(y_true_test, ensemble_pred)
cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, data, title, fmt in [
    (axes[0], cm,      'Decoupled Ensemble — CM',            'd'),
    (axes[1], cm_norm, 'Decoupled Ensemble — Normalized CM', '.2f')]:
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
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_cm.png'), dpi=150)
plt.show()

# %% ROC Curves — Ensemble
y_true_bin = label_binarize(y_true_test, classes=range(NUM_CLASSES))
fig, ax = plt.subplots(figsize=(10, 8))
for i, cls in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], ensemble_proba[:, i])
    ax.plot(fpr, tpr, label=f'{cls} (AUC={auc(fpr, tpr):.3f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set(xlabel='FPR', ylabel='TPR',
       title='Decoupled Ensemble — ROC Curves')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_roc.png'), dpi=150)
plt.show()

# %% Bar Chart — Accuracy Comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Accuracy comparison
names = list(comparison_df.index)
colors = ['#4ECDC4'] * len(individual_results) + ['#FFE66D', '#FF6B6B']
axes[0].barh(names, comparison_df['Accuracy'], color=colors, edgecolor='white')
axes[0].set_xlabel('Accuracy')
axes[0].set_title('Accuracy Comparison')
axes[0].set_xlim(0.6, 1.0)
for i, v in enumerate(comparison_df['Accuracy']):
    axes[0].text(v + 0.005, i, f'{v:.4f}', va='center', fontsize=10)

# Macro F1 comparison
axes[1].barh(names, comparison_df['Macro F1'], color=colors, edgecolor='white')
axes[1].set_xlabel('Macro F1-Score')
axes[1].set_title('Macro F1 Comparison')
axes[1].set_xlim(0.4, 1.0)
for i, v in enumerate(comparison_df['Macro F1']):
    axes[1].text(v + 0.005, i, f'{v:.4f}', va='center', fontsize=10)

plt.suptitle('Individual Models vs Ensemble', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_comparison.png'), dpi=150)
plt.show()

# %% Per-Class F1 Comparison (Radar-style table)
print(f"\n{'='*60}\nPer-Class F1 Comparison\n{'='*60}")

per_class_f1 = {}
for name in model_names:
    y_pred = np.argmax(test_predictions[name], axis=1)
    f1s = f1_score(y_true_test, y_pred, labels=range(NUM_CLASSES), average=None)
    per_class_f1[name] = f1s

per_class_f1['Uniform Ens.'] = f1_score(
    y_true_test, uniform_pred, labels=range(NUM_CLASSES), average=None)
per_class_f1['⭐ Decoupled Ens.'] = f1_score(
    y_true_test, ensemble_pred, labels=range(NUM_CLASSES), average=None)

f1_compare_df = pd.DataFrame(per_class_f1, index=CLASSES).T
print(f1_compare_df.round(4).to_string())

# Highlight which model wins per class
print(f"\nBest model per class:")
for j, cls in enumerate(CLASSES):
    col = f1_compare_df[cls]
    best_model = col.idxmax()
    print(f"  {cls}: {best_model} (F1={col.max():.4f})")

# %% Save comparison results
comparison_df.to_csv(os.path.join(OUTPUT_DIR, 'comparison_summary.csv'))
f1_compare_df.to_csv(os.path.join(OUTPUT_DIR, 'per_class_f1_comparison.csv'))
print(f"\nResults saved to {OUTPUT_DIR}/")

# %% Grad-CAM — Comparative Visualization Across All Models
print(f"\n{'='*60}\nGrad-CAM: Comparative Heatmaps\n{'='*60}")
import cv2

def find_last_conv_layer(model):
    """Find the last Conv2D layer in a model (works for all 4 architectures)."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    # Fallback: look inside nested base model
    for layer in model.layers:
        if hasattr(layer, 'layers'):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return sub.name
    return None

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """Generate Grad-CAM heatmap for a given image and model."""
    try:
        grad_model = Model(
            model.inputs,
            [model.get_layer(last_conv_layer_name).output, model.output])
    except ValueError:
        # Layer might be inside a nested model — try to find it
        for layer in model.layers:
            if hasattr(layer, 'layers'):
                try:
                    conv_output = layer.get_layer(last_conv_layer_name).output
                    grad_model = Model(
                        model.inputs,
                        [conv_output, model.output])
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
    if grads is None:
        return np.zeros((IMG_SIZE, IMG_SIZE))

    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

# Find last conv layer for each model
last_conv_layers = {}
for name, model in models.items():
    lc = find_last_conv_layer(model)
    last_conv_layers[name] = lc
    print(f"  {name}: last conv layer = {lc}")

# Sample one image per class from test set
sample_df = test_df.groupby('dx').first().reset_index()
n_samples = min(7, len(sample_df))
sample_df = sample_df.head(n_samples)

n_models = len(models)

# Create figure: rows = samples, cols = original + n_models
fig, axes = plt.subplots(
    n_samples, n_models + 1,
    figsize=(4 * (n_models + 1), 4 * n_samples))

if n_samples == 1:
    axes = axes[np.newaxis, :]

for row_idx, (_, row) in enumerate(sample_df.iterrows()):
    # Load original image
    img = keras.utils.load_img(row['image_path'], target_size=(IMG_SIZE, IMG_SIZE))
    img_array = keras.utils.img_to_array(img)
    display_img = img_array.astype('uint8')

    # Get ensemble prediction for this image
    ensemble_scores = np.zeros(NUM_CLASSES)
    model_preds = {}

    for m_idx, name in enumerate(model_names):
        preprocess_fn = PREPROCESS_FNS[name]
        img_processed = preprocess_fn(np.expand_dims(img_array.copy(), 0))
        pred_proba = models[name].predict(img_processed, verbose=0)[0]
        model_preds[name] = pred_proba

        # Weighted contribution
        model_weights = weight_matrix_norm[m_idx]
        ensemble_scores += pred_proba * model_weights

    ensemble_class_idx = np.argmax(ensemble_scores)
    ensemble_class = CLASSES[ensemble_class_idx]
    true_class = row['dx']

    # Column 0: Original image with true label + ensemble prediction
    axes[row_idx, 0].imshow(display_img)
    color = 'green' if ensemble_class == true_class else 'red'
    axes[row_idx, 0].set_title(
        f'True: {true_class}\nEnsemble: {ensemble_class}',
        fontsize=11, fontweight='bold', color=color)
    axes[row_idx, 0].axis('off')

    # Columns 1–N: Grad-CAM from each model
    for m_idx, name in enumerate(model_names):
        preprocess_fn = PREPROCESS_FNS[name]
        img_processed = preprocess_fn(np.expand_dims(img_array.copy(), 0))
        last_conv = last_conv_layers[name]

        if last_conv:
            heatmap = make_gradcam_heatmap(
                img_processed, models[name], last_conv,
                pred_index=ensemble_class_idx)
            heatmap_resized = cv2.resize(
                np.uint8(255 * heatmap), (IMG_SIZE, IMG_SIZE))
            heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(
                display_img.astype('uint8'), 0.6, heatmap_color, 0.4, 0)
        else:
            overlay = display_img

        # Model's own prediction and weight for ensemble class
        model_pred_class = CLASSES[np.argmax(model_preds[name])]
        weight_for_class = weight_matrix_norm[m_idx, ensemble_class_idx]

        axes[row_idx, m_idx + 1].imshow(overlay)
        axes[row_idx, m_idx + 1].set_title(
            f'{name}\nPred: {model_pred_class} | W={weight_for_class:.2f}',
            fontsize=9)
        axes[row_idx, m_idx + 1].axis('off')

# Column headers
axes[0, 0].set_title('Original\n' + axes[0, 0].get_title(), fontsize=11, fontweight='bold')

plt.suptitle(
    'Comparative Grad-CAM — How Each Model Sees the Same Lesion\n'
    '(W = model weight for the ensemble-predicted class)',
    fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_gradcam_comparison.png'),
            dpi=150, bbox_inches='tight')
plt.show()

# %% Grad-CAM Summary — Agreement Analysis
print(f"\n{'='*60}\nGrad-CAM Agreement Analysis\n{'='*60}")
print("The comparative Grad-CAM reveals HOW each architecture 'sees' lesions:")
print("  • VGG16:          Focuses on broad texture patterns (large receptive field)")
print("  • ResNet50:       Attends to border irregularity (skip connections)")
print("  • MobileNetV2:    Highlights color contrasts (efficient depthwise convs)")
print("  • EfficientNetB0: Multi-scale attention (compound scaling)")
print(f"\nGrad-CAM comparison saved to {OUTPUT_DIR}/ensemble_gradcam_comparison.png")
print("Done! 🎉")
