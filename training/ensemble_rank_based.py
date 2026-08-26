# %% [markdown]
# # X-Skin — Rank-Based Ensemble (Borda Count)
#
# **Goal**: Overcome the "overconfidence" problem inherent in Neural Networks.
# Instead of averaging raw probability percentages (which allows one highly 
# confident model to overpower the others), this script uses **Borda Count**.
# 
# **Logic**:
# - Each model ranks the 7 classes for an image.
# - 1st choice = 6 points, 2nd choice = 5 points... 7th choice = 0 points.
# - Points are tallied across all 4 models. 
# - The class with the highest total points wins.
#
# **Environment**: Kaggle

# %% Configuration
import os, warnings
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

warnings.filterwarnings('ignore')

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

IMG_SIZE = 224
BATCH_SIZE = 32
DATA_DIR = "/kaggle/input/skin-cancer-mnist-ham10000"
OUTPUT_DIR = "results_rank_based"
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
    raise ValueError(f"Need at least 2 models for an ensemble.")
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

# %% Inference & Borda Count Logic
print(f"\n{'='*60}\nPhase 1: Generating Predictions\n{'='*60}")
test_probs = {}
y_test = None

for name in model_names:
    print(f"Predicting with {name}...")
    p_test, y_t = get_predictions(models[name], test_df, PREPROCESS_FNS[name])
    test_probs[name] = p_test
    y_test = y_t

print(f"\n{'='*60}\nPhase 2: Applying Borda Count Ranking\n{'='*60}")
# Initialize points matrix (num_samples, num_classes)
borda_scores = np.zeros((len(y_test), NUM_CLASSES))

for name in model_names:
    probs = test_probs[name]
    # argsort gives indices that would sort the array (lowest to highest)
    # We want rank points: lowest gets 0 points, highest gets NUM_CLASSES-1 points
    ranks = np.argsort(probs, axis=1)
    
    # We need to map the ranks to points.
    # If ranks[i] = [5, 2, 0, 1, 3, 4, 6] (meaning class 6 is highest prob)
    # Then class 6 gets 6 points, class 4 gets 5 points, etc.
    # An elegant way to do this in numpy:
    points = np.empty_like(ranks)
    for i in range(len(probs)):
        # Assign points to each class based on its position in the sorted array
        np.put_along_axis(points[i], ranks[i], np.arange(NUM_CLASSES), axis=0)
    
    borda_scores += points

# Final Prediction is the class with the highest Borda Score
rank_preds = np.argmax(borda_scores, axis=1)

print("Borda Count Tallying Complete.")

# %% Evaluation
print(f"\n{'='*60}\nPhase 3: Evaluation\n{'='*60}")

results = {}

# Evaluate individual models
for i, name in enumerate(model_names):
    p = test_probs[name]
    pred = np.argmax(p, axis=1)
    results[name] = {
        'Accuracy': np.mean(pred == y_test),
        'Macro F1': f1_score(y_test, pred, average='macro')
    }

# Evaluate Rank-Based Ensemble
results['Rank-Based Voting'] = {
    'Accuracy': np.mean(rank_preds == y_test),
    'Macro F1': f1_score(y_test, rank_preds, average='macro')
}

res_df = pd.DataFrame(results).T.round(4)
print(res_df.to_string())

# Detailed Report
print(f"\nClassification Report for Rank-Based Voting:\n")
print(classification_report(y_test, rank_preds, target_names=CLASSES, digits=4))

# Confusion Matrix
cm = confusion_matrix(y_test, rank_preds)
cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, data, title, fmt in [(axes[0], cm, 'Rank-Based Ensemble - CM', 'd'),
                             (axes[1], cm_norm, 'Rank-Based Ensemble - Norm CM', '.2f')]:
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
plt.savefig(os.path.join(OUTPUT_DIR, 'rank_based_cm.png'), dpi=150)
plt.show()

# %% Grad-CAM Visualization
print(f"\n{'='*60}\nGrad-CAM: Explaining the Ensemble\n{'='*60}")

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

    # Get single image Borda logic to find the final ensemble prediction
    single_probs = []
    cnn_preds = {}
    for name in model_names:
        p = models[name].predict(PREPROCESS_FNS[name](np.expand_dims(img_array.copy(), 0)), verbose=0)[0]
        single_probs.append(p)
        cnn_preds[name] = CLASSES[np.argmax(p)]
    
    # Borda Tally
    single_scores = np.zeros(NUM_CLASSES)
    for p in single_probs:
        ranks = np.argsort(p)
        points = np.empty_like(ranks)
        np.put_along_axis(points, ranks, np.arange(NUM_CLASSES), axis=0)
        single_scores += points
    
    final_pred_idx = np.argmax(single_scores)
    final_class = CLASSES[final_pred_idx]

    # Plot Original
    axes[row_idx, 0].imshow(display_img)
    color = 'green' if final_class == true_class else 'red'
    axes[row_idx, 0].set_title(f'True: {true_class}\nRank-Based: {final_class}', fontsize=11, fontweight='bold', color=color)
    axes[row_idx, 0].axis('off')

    # Plot Grad-CAMs
    for m_idx, name in enumerate(model_names):
        heatmap = make_gradcam_heatmap(
            PREPROCESS_FNS[name](np.expand_dims(img_array.copy(), 0)), 
            models[name], last_conv_layers[name], pred_index=final_pred_idx)
            
        heatmap_resized = cv2.resize(np.uint8(255 * heatmap), (IMG_SIZE, IMG_SIZE))
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(display_img, 0.6, heatmap_color, 0.4, 0)
        
        # Calculate points this model awarded to the winning class
        p = single_probs[m_idx]
        winning_class_rank = np.where(np.argsort(p) == final_pred_idx)[0][0]
        points_awarded = winning_class_rank # 0 to 6
        
        axes[row_idx, m_idx + 1].imshow(overlay)
        axes[row_idx, m_idx + 1].set_title(f'{name}\nPred: {cnn_preds[name]} | Pts given: {points_awarded}/6', fontsize=9)
        axes[row_idx, m_idx + 1].axis('off')

axes[0, 0].set_title('Original\n' + axes[0, 0].get_title(), fontsize=11, fontweight='bold')
plt.suptitle('Rank-Based (Borda Count) Ensemble Grad-CAM Across All Classes', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'rank_based_gradcam.png'), dpi=150, bbox_inches='tight')
plt.show()

print(f"\nDone! Rank-Based Ensemble results saved to {OUTPUT_DIR}/")
