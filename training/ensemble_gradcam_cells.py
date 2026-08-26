# %% Grad-CAM — Comparative Visualization Across All Models
# ADD THESE CELLS to the end of your already-running ensemble notebook.
# All variables (models, weight_matrix_norm, model_names, CLASSES, etc.)
# must already be in memory from the earlier cells.

import cv2

def find_last_conv_layer(model):
    """Find the last Conv2D layer in a model (works for all 4 architectures)."""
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
    """Generate Grad-CAM heatmap for a given image and model."""
    try:
        grad_model = Model(
            model.inputs,
            [model.get_layer(last_conv_layer_name).output, model.output])
    except ValueError:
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

print("Grad-CAM functions loaded ✓")

# %% Find last conv layer for each model
last_conv_layers = {}
for name, model in models.items():
    lc = find_last_conv_layer(model)
    last_conv_layers[name] = lc
    print(f"  {name}: last conv layer = {lc}")

# %% Generate Comparative Grad-CAM
sample_df = test_df.groupby('dx').first().reset_index()
n_samples = min(7, len(sample_df))
sample_df = sample_df.head(n_samples)
n_models = len(models)

fig, axes = plt.subplots(
    n_samples, n_models + 1,
    figsize=(4 * (n_models + 1), 4 * n_samples))

if n_samples == 1:
    axes = axes[np.newaxis, :]

for row_idx, (_, row) in enumerate(sample_df.iterrows()):
    img = keras.utils.load_img(row['image_path'], target_size=(IMG_SIZE, IMG_SIZE))
    img_array = keras.utils.img_to_array(img)
    display_img = img_array.astype('uint8')

    # Get ensemble prediction
    ensemble_scores = np.zeros(NUM_CLASSES)
    model_preds = {}
    for m_idx, name in enumerate(model_names):
        preprocess_fn = PREPROCESS_FNS[name]
        img_processed = preprocess_fn(np.expand_dims(img_array.copy(), 0))
        pred_proba = models[name].predict(img_processed, verbose=0)[0]
        model_preds[name] = pred_proba
        ensemble_scores += pred_proba * weight_matrix_norm[m_idx]

    ensemble_class_idx = np.argmax(ensemble_scores)
    ensemble_class = CLASSES[ensemble_class_idx]
    true_class = row['dx']

    # Column 0: Original image
    axes[row_idx, 0].imshow(display_img)
    color = 'green' if ensemble_class == true_class else 'red'
    axes[row_idx, 0].set_title(
        f'True: {true_class}\nEnsemble: {ensemble_class}',
        fontsize=11, fontweight='bold', color=color)
    axes[row_idx, 0].axis('off')

    # Columns 1–N: Grad-CAM per model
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

        model_pred_class = CLASSES[np.argmax(model_preds[name])]
        weight_for_class = weight_matrix_norm[m_idx, ensemble_class_idx]

        axes[row_idx, m_idx + 1].imshow(overlay)
        axes[row_idx, m_idx + 1].set_title(
            f'{name}\nPred: {model_pred_class} | W={weight_for_class:.2f}',
            fontsize=9)
        axes[row_idx, m_idx + 1].axis('off')

plt.suptitle(
    'Comparative Grad-CAM — How Each Model Sees the Same Lesion\n'
    '(W = model weight for the ensemble-predicted class)',
    fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_gradcam_comparison.png'),
            dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved to {OUTPUT_DIR}/ensemble_gradcam_comparison.png")
