import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 224

# Mapping for specific preprocessing functions
PREPROCESS_MAP = {
    "VGG16": tf.keras.applications.vgg16.preprocess_input,
    "ResNet50": tf.keras.applications.resnet50.preprocess_input,
    "MobileNetV2": tf.keras.applications.mobilenet_v2.preprocess_input,
    "EfficientNetB0": tf.keras.applications.efficientnet.preprocess_input,
}

# We will load these dynamically from the JSON file now
F1_WEIGHTS = {}

class InferenceEngine:
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.models = {}
        self.meta_rf = None
        self.available_architectures = []

    def load_models(self):
        """Loads available Keras models and the Random Forest meta-learner from the models directory."""
        # Note: Streamlit will cache this call.
        # Load base CNN models
        for file in os.listdir(self.models_dir):
            path = os.path.join(self.models_dir, file)
            if file.endswith(".keras") or file.endswith(".h5"):
                name = file.split("_")[0].replace("efficientnetb0", "EfficientNetB0").replace("mobilenetv2", "MobileNetV2").replace("resnet50", "ResNet50").replace("vgg16", "VGG16")
                if "vgg" in file.lower(): name = "VGG16"
                elif "resnet" in file.lower(): name = "ResNet50"
                elif "mobile" in file.lower(): name = "MobileNetV2"
                elif "efficient" in file.lower(): name = "EfficientNetB0"
                
                try:
                    self.models[name] = keras.models.load_model(path, compile=False)
                    self.available_architectures.append(name)
                except Exception as e:
                    print(f"Error loading {file}: {e}")
                    
        # Load Stacking Meta-Learner
        rf_path = os.path.join(self.models_dir, "stacking_ensemble", "meta_rf.pkl")
        if os.path.exists(rf_path):
            try:
                with open(rf_path, 'rb') as f:
                    self.meta_rf = pickle.load(f)
            except Exception as e:
                print(f"Error loading meta_rf.pkl: {e}")

        # Load Decoupled Ensemble Weights
        weights_path = os.path.join(self.models_dir, "decoupled_ensemble", "ensemble_weights.json")
        if os.path.exists(weights_path):
            import json
            try:
                with open(weights_path, 'r') as f:
                    weights_dict = json.load(f)
                    global F1_WEIGHTS
                    for model_name, weights in weights_dict.items():
                        # Convert the list of weights to a numpy array ordered by CLASSES
                        F1_WEIGHTS[model_name] = np.array([weights.get(c, 1.0) for c in CLASSES])
            except Exception as e:
                print(f"Error loading ensemble_weights.json: {e}")

        
        return self.available_architectures, self.meta_rf is not None

    def preprocess_image(self, image: Image.Image, model_name: str):
        """Resizes and applies model-specific preprocessing."""
        img = image.convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = keras.utils.img_to_array(img)
        img_array_expanded = np.expand_dims(img_array.copy(), axis=0)
        
        if model_name in PREPROCESS_MAP:
            img_array_expanded = PREPROCESS_MAP[model_name](img_array_expanded)
            
        return img_array_expanded, img_array

    def predict_single_model(self, image: Image.Image, model_name: str):
        """Runs inference using a single base model."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not loaded.")
            
        processed_img, raw_array = self.preprocess_image(image, model_name)
        probs = self.models[model_name].predict(processed_img, verbose=0)[0]
        
        return probs, raw_array

    def predict_weighted_voting(self, image: Image.Image):
        """Runs the Decoupled Weighted Soft-Voting Ensemble."""
        if not self.models:
            raise ValueError("No models loaded for ensembling.")
            
        weighted_sum = np.zeros(NUM_CLASSES)
        for name in self.models:
            probs, _ = self.predict_single_model(image, name)
            weight = F1_WEIGHTS.get(name, np.ones(NUM_CLASSES))
            weighted_sum += (probs * weight)
            
        final_probs = weighted_sum / np.sum(weighted_sum)
        return final_probs

    def predict_rank_based(self, image: Image.Image):
        """Runs the Rank-Based (Borda Count) Ensemble."""
        if not self.models:
            raise ValueError("No models loaded for ensembling.")
            
        borda_scores = np.zeros(NUM_CLASSES)
        for name in self.models:
            probs, _ = self.predict_single_model(image, name)
            ranks = np.argsort(probs)
            points = np.empty_like(ranks)
            np.put_along_axis(points, ranks, np.arange(NUM_CLASSES), axis=0)
            borda_scores += points
            
        # Convert Borda scores to a pseudo-probability distribution for the UI pie chart
        final_probs = borda_scores / np.sum(borda_scores)
        return final_probs

    def predict_stacking(self, image: Image.Image):
        """Runs the Random Forest Stacking Ensemble."""
        if not self.models or self.meta_rf is None:
            raise ValueError("Stacking ensemble requires all models and the meta_rf.pkl file.")
            
        # Ensure consistent ordering of features (VGG -> ResNet -> MobileNet -> EfficientNet)
        ordered_names = ["VGG16", "ResNet50", "MobileNetV2", "EfficientNetB0"]
        all_probs = []
        for name in ordered_names:
            if name in self.models:
                probs, _ = self.predict_single_model(image, name)
                all_probs.append(probs)
            else:
                # If a model is missing, pad with zeros (not ideal, but prevents hard crash)
                all_probs.append(np.zeros(NUM_CLASSES))
                
        features = np.hstack(all_probs).reshape(1, -1)
        final_probs = self.meta_rf.predict_proba(features)[0]
        return final_probs
