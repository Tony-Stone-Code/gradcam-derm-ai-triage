import numpy as np
from PIL import Image
import os
import sys

# Add hf_space to path
sys.path.append(os.path.join(os.getcwd(), "hf_space"))
from inference import InferenceEngine
from xai_utils import make_gradcam_heatmap, overlay_heatmap

def test_inference():
    print("Initializing engine...")
    engine = InferenceEngine(models_dir="hf_space/models")
    avail, has_rf = engine.get_available_models()
    print("Available models:", avail)
    
    # Create a dummy image
    print("Creating dummy image...")
    dummy_img = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))
    
    print("Preprocessing...")
    model_name = avail[0] if avail else None
    if not model_name:
        print("No models found!")
        return
        
    print(f"Testing with model: {model_name}")
    processed_img, raw_array = engine.preprocess_image(dummy_img, model_name)
    
    print("Predicting...")
    probs, _ = engine.predict_single_model(dummy_img, model_name)
    print("Probs:", probs)
    
    print("Grad-CAM...")
    xai_model = engine._get_or_load_model(model_name)
    heatmap = make_gradcam_heatmap(processed_img, xai_model)
    print("Heatmap shape:", heatmap.shape)
    
    print("Overlaying...")
    overlay = overlay_heatmap(raw_array, heatmap)
    print("Done!")

if __name__ == "__main__":
    test_inference()
