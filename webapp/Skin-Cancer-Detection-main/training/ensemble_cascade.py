# %% [markdown]
# # X-Skin — Confidence-Gated Cascade (Mobile-Optimized)
#
# **Goal**: Simulate a real-world mobile deployment constraint. 
# Running a massive 4-model Stacking Ensemble on a mobile device is impossible.
# Instead, this script implements a **Cascade**:
#   - **Stage 1 (On-Device)**: The image runs through MobileNetV2 (3.4M params).
#   - **Decision**: If MobileNet is highly confident (e.g., >90%), we accept it.
#   - **Stage 2 (Cloud Fallback)**: If uncertain, the image is sent to the cloud 
#     where the heavy Stacking Ensemble processes it.
#
# This script calculates how much compute/bandwidth we save vs. how much accuracy 
# we lose at various confidence thresholds.
#
# **Environment**: Kaggle

# %% Configuration
import os, warnings, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

warnings.filterwarnings('ignore')

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

IMG_SIZE = 224
BATCH_SIZE = 32
DATA_DIR = "/kaggle/input/skin-cancer-mnist-ham10000"
OUTPUT_DIR = "results_cascade"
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

META_RF_PATH = "results_stacking/meta_rf.pkl"

# %% Data Loading (Test Set Only needed for simulation)
metadata_path = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
df = pd.read_csv(metadata_path)

def find_image_path(image_id):
    for subdir in ['HAM10000_images_part_1', 'HAM10000_images_part_2']:
        path = os.path.join(DATA_DIR, subdir, f"{image_id}.jpg")
        if os.path.exists(path): return path
    return os.path.join(DATA_DIR, f"{image_id}.jpg") if os.path.exists(os.path.join(DATA_DIR, f"{image_id}.jpg")) else None

df['image_path'] = df['image_id'].apply(find_image_path)
df = df.dropna(subset=['image_path'])

CLASSES = sorted(df['dx'].unique())
NUM_CLASSES = len(CLASSES)

_, temp_df = train_test_split(df, test_size=0.2, stratify=df['dx'], random_state=SEED)
_, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['dx'], random_state=SEED)

print(f"Test Set: {len(test_df)} images to simulate")

# %% Load Models & Meta-Learner
print(f"\n{'='*60}\nLoading base models & meta-learner...\n{'='*60}")
models = {}
for name, path in MODEL_PATHS.items():
    if os.path.exists(path):
        models[name] = keras.models.load_model(path)
        print(f"  ✓ {name} loaded")

if not os.path.exists(META_RF_PATH):
    raise FileNotFoundError(f"Meta-learner not found at {META_RF_PATH}. Run stacking script first.")
with open(META_RF_PATH, 'rb') as f:
    meta_rf = pickle.load(f)
print("  ✓ Meta-Learner (Random Forest) loaded")

def get_predictions(model, dataframe, preprocess_fn):
    datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)
    gen = datagen.flow_from_dataframe(
        dataframe, x_col='image_path', y_col='dx',
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode='categorical', classes=CLASSES, shuffle=False)
    gen.reset()
    return model.predict(gen, verbose=0), gen.classes

# %% Generate Predictions for Simulation
print(f"\nGenerating predictions across all models on test set...")
test_probs = {}
y_test = None
for name in MODEL_PATHS.keys():
    p, y = get_predictions(models[name], test_df, PREPROCESS_FNS[name])
    test_probs[name] = p
    y_test = y

# Pre-compute heavy Stacking predictions for all test images
# (In real life, we only compute this if MobileNet is uncertain)
X_test_stack = np.hstack([test_probs[n] for n in MODEL_PATHS.keys()])
stacking_preds = meta_rf.predict(X_test_stack)

# Extract MobileNetV2 probabilities and max confidences
mobilenet_probs = test_probs["MobileNetV2"]
mobilenet_max_conf = np.max(mobilenet_probs, axis=1)
mobilenet_preds = np.argmax(mobilenet_probs, axis=1)

# Baseline metrics
mob_acc = accuracy_score(y_test, mobilenet_preds)
stack_acc = accuracy_score(y_test, stacking_preds)
print(f"\nBaselines:")
print(f"  MobileNetV2 Only Accuracy:  {mob_acc:.4f}")
print(f"  Heavy Stacking Accuracy:    {stack_acc:.4f}")

# %% Simulate the Cascade at Various Thresholds
print(f"\n{'='*60}\nSimulating Mobile Cascade\n{'='*60}")

thresholds = np.linspace(0.40, 0.99, 60)
cascade_accuracies = []
pct_handled_locally = []

for t in thresholds:
    # Which images does MobileNet feel confident about?
    local_mask = mobilenet_max_conf >= t
    
    # Cascade Prediction Array
    final_preds = np.zeros_like(y_test)
    
    # Confident images -> Use MobileNet (Fast, Local)
    final_preds[local_mask] = mobilenet_preds[local_mask]
    
    # Uncertain images -> Use Stacking Ensemble (Slow, Cloud)
    final_preds[~local_mask] = stacking_preds[~local_mask]
    
    # Calculate metrics
    acc = accuracy_score(y_test, final_preds)
    pct_local = np.mean(local_mask) * 100
    
    cascade_accuracies.append(acc)
    pct_handled_locally.append(pct_local)

cascade_accuracies = np.array(cascade_accuracies)
pct_handled_locally = np.array(pct_handled_locally)

# Find optimal threshold (e.g., maintaining 99% of max accuracy)
optimal_idx = np.where(cascade_accuracies >= stack_acc * 0.99)[0][0]
opt_t = thresholds[optimal_idx]
opt_acc = cascade_accuracies[optimal_idx]
opt_local = pct_handled_locally[optimal_idx]

print(f"Optimal Mobile-Gated Threshold: {opt_t:.2f}")
print(f"  -> At this threshold, {opt_local:.1f}% of images are processed locally on-device!")
print(f"  -> Only {100-opt_local:.1f}% of images need to be sent to the cloud.")
print(f"  -> Final Accuracy: {opt_acc:.4f} (Retains 99% of heavy ensemble performance)")

# %% Visualization: Accuracy vs Efficiency Tradeoff
fig, ax1 = plt.subplots(figsize=(10, 6))

color1 = '#2E86AB'
ax1.set_xlabel('MobileNet Confidence Threshold')
ax1.set_ylabel('Cascade Accuracy', color=color1)
ax1.plot(thresholds, cascade_accuracies, color=color1, linewidth=3, label='Cascade Accuracy')
ax1.axhline(stack_acc, color='grey', linestyle='--', alpha=0.5, label='Max Stack Accuracy')
ax1.axhline(mob_acc, color='grey', linestyle=':', alpha=0.5, label='Min MobileNet Accuracy')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_ylim(min(mob_acc, min(cascade_accuracies)) - 0.01, stack_acc + 0.01)

ax2 = ax1.twinx()  
color2 = '#F24236'
ax2.set_ylabel('% Images Processed Locally (Mobile)', color=color2)  
ax2.plot(thresholds, pct_handled_locally, color=color2, linewidth=3, linestyle='-.', label='% Local')
ax2.tick_params(axis='y', labelcolor=color2)
ax2.set_ylim(0, 105)

# Highlight optimal point
ax1.axvline(opt_t, color='black', linestyle='--')
ax1.scatter(opt_t, opt_acc, color='black', s=100, zorder=5)
ax1.annotate(f'Optimal:\n{opt_local:.0f}% Local\nAcc: {opt_acc:.3f}', 
             xy=(opt_t, opt_acc), xytext=(opt_t-0.1, opt_acc-0.03),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))

fig.suptitle('Confidence-Gated Cascade: Mobile Efficiency vs Accuracy', fontsize=14, fontweight='bold')
ax1.set_title('Sending only uncertain images to the heavy cloud ensemble')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower left')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'cascade_tradeoff_curve.png'), dpi=150)
plt.show()

# %% Final Summary DataFrame
summary_df = pd.DataFrame({
    'Threshold': thresholds,
    'Accuracy': cascade_accuracies,
    '% Handled Locally (Fast)': pct_handled_locally,
    '% Sent to Cloud (Slow)': 100 - pct_handled_locally
})
summary_df.to_csv(os.path.join(OUTPUT_DIR, 'cascade_simulation_results.csv'), index=False)

print(f"\nResults saved to {OUTPUT_DIR}/")

# %% Grad-CAM: Visualizing the Cascade Routing
print(f"\n{'='*60}\nGrad-CAM: Cascade Routing Visualization\n{'='*60}")
import cv2

def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D): return layer.name
    for layer in model.layers:
        if hasattr(layer, 'layers'):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D): return sub.name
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
                except ValueError: continue
        else: return np.zeros((IMG_SIZE, IMG_SIZE))
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None: pred_index = tf.argmax(predictions[0])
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
model_names = list(models.keys())

# Find 2 images handled locally (MobileNet confident) and 2 sent to cloud (MobileNet uncertain)
local_indices = np.where(mobilenet_max_conf >= opt_t)[0]
cloud_indices = np.where(mobilenet_max_conf < opt_t)[0]

sample_indices = list(local_indices[:2]) + list(cloud_indices[:2])
n_samples = len(sample_indices)

fig, axes = plt.subplots(n_samples, len(models) + 1, figsize=(4 * (len(models) + 1), 4 * n_samples))

for i, idx in enumerate(sample_indices):
    row = test_df.iloc[idx]
    img = keras.utils.load_img(row['image_path'], target_size=(IMG_SIZE, IMG_SIZE))
    img_array = keras.utils.img_to_array(img)
    display_img = img_array.astype('uint8')
    true_class = row['dx']
    
    mob_conf = mobilenet_max_conf[idx]
    is_local = mob_conf >= opt_t
    routing = "LOCAL (MobileNet)" if is_local else "CLOUD (Stacking)"
    
    # Get predictions
    single_probs = []
    cnn_preds = {}
    for name in model_names:
        p = models[name].predict(PREPROCESS_FNS[name](np.expand_dims(img_array.copy(), 0)), verbose=0)[0]
        single_probs.append(p)
        cnn_preds[name] = CLASSES[np.argmax(p)]
        
    X_single = np.hstack(single_probs).reshape(1, -1)
    meta_pred_idx = meta_rf.predict(X_single)[0]
    meta_class = CLASSES[meta_pred_idx]
    
    final_class = cnn_preds["MobileNetV2"] if is_local else meta_class
    color = 'green' if final_class == true_class else 'red'

    # Column 0: Original & Routing Decision
    axes[i, 0].imshow(display_img)
    axes[i, 0].set_title(f"True: {true_class} | Final: {final_class}\nRoute: {routing}\nMobConf: {mob_conf:.2f} (T={opt_t:.2f})", 
                         fontsize=10, fontweight='bold', color=color)
    axes[i, 0].axis('off')
    
    # Heatmaps
    for m_idx, name in enumerate(model_names):
        ax = axes[i, m_idx + 1]
        
        # If routed locally, only MobileNet actually ran. Blank out the others to simulate reality.
        if is_local and name != "MobileNetV2":
            ax.imshow(np.zeros_like(display_img) + 240) # Light grey square
            ax.set_title(f"{name}\n(Did not run to save battery)", fontsize=9, color='grey')
            ax.axis('off')
            continue
            
        # Draw heatmap
        heatmap = make_gradcam_heatmap(
            PREPROCESS_FNS[name](np.expand_dims(img_array.copy(), 0)), 
            models[name], last_conv_layers[name], 
            pred_index=np.argmax(single_probs[m_idx]))
            
        heatmap_resized = cv2.resize(np.uint8(255 * heatmap), (IMG_SIZE, IMG_SIZE))
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(display_img, 0.6, heatmap_color, 0.4, 0)
        
        ax.imshow(overlay)
        ax.set_title(f'{name}\nPred: {cnn_preds[name]}', fontsize=9)
        ax.axis('off')

plt.suptitle('Cascade Routing: Local vs Cloud Execution', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'cascade_routing_gradcam.png'), dpi=150, bbox_inches='tight')
plt.show()

print(f"\nDone! Cascade Grad-CAM saved to {OUTPUT_DIR}/cascade_routing_gradcam.png")
print("🎉 All Cascade Simulations Complete! 🎉")
