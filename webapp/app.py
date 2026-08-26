import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image
import os
import cv2

from inference import InferenceEngine, CLASSES
from xai_utils import make_gradcam_heatmap, overlay_heatmap

# Page Configuration
st.set_page_config(
    page_title="X-Skin Diagnostic AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional aesthetic and mobile responsiveness
st.markdown("""
<style>
    .big-font { font-size:24px !important; font-weight: bold; }
    .stProgress > div > div > div > div { background-color: #4CAF50; }
    .stat-box { padding: 20px; border-radius: 10px; background-color: #f0f2f6; margin-bottom: 20px; }
    .dark-stat-box { padding: 20px; border-radius: 10px; background-color: #262730; margin-bottom: 20px; }
</style>
""", unsafe_allow_html=True)

# Initialization
@st.cache_resource
def load_engine():
    engine = InferenceEngine(models_dir="models")
    avail, has_rf = engine.get_available_models()
    return engine, avail, has_rf

engine, available_models, has_rf = load_engine()

# =============================================
# LAYER 1: Pre-Model Image Sanity Check
# Catches obviously invalid inputs (black screens,
# solid colors, non-skin objects) BEFORE burning
# GPU time on model inference.
# =============================================
MIN_PIXEL_STD = 15        # Images with std < 15 are nearly uniform (black/white/solid)
MIN_EDGE_DENSITY = 0.001  # Images with < 0.1% edge pixels are featureless blobs (lowered for smooth dermatoscopic images)
MIN_SKIN_RATIO = 0.15     # At least 15% of pixels must be in broad skin-tone range

def is_valid_image(pil_image):
    """Check basic image statistics before sending to the model.
    Returns (is_valid, reason_string).
    """
    img_array = np.array(pil_image.convert("RGB").resize((224, 224)))
    
    # Check 1: Pixel variance — catches black screens, white screens, solid colors
    pixel_std = np.std(img_array)
    if pixel_std < MIN_PIXEL_STD:
        return False, f"Image is nearly uniform (pixel std: {pixel_std:.1f}). This does not appear to be a photograph."
    
    # Check 2: Edge density — catches featureless blobs (blank walls, sky photos)
    gray = np.mean(img_array, axis=2).astype(np.uint8)
    gx = np.abs(np.diff(gray.astype(float), axis=1))
    gy = np.abs(np.diff(gray.astype(float), axis=0))
    edges_x = np.sum(gx > 20) / gx.size
    edges_y = np.sum(gy > 20) / gy.size
    edge_density = (edges_x + edges_y) / 2
    if edge_density < MIN_EDGE_DENSITY:
        return False, f"Image lacks sufficient visual detail (edge density: {edge_density*100:.2f}%). This does not appear to be a medical photograph."
    
    # Check 3: Skin-tone prevalence — catches non-skin objects (mousepads, electronics, etc.)
    # Dermatoscopic images always have skin-colored pixels. Even dark skin has warm HSV hue.
    # HSV in OpenCV: H=0-180, S=0-255, V=0-255
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    
    # Broad skin-tone mask covering all skin colors (very light to very dark)
    # Hue 0-25 covers pinks, reds, oranges, browns (most skin tones)
    # Hue 160-180 covers reddish/pinkish tones (flushed skin, vascular lesions)
    warm_hue = (h <= 25) | (h >= 160)
    min_saturation = s >= 10       # Not completely gray
    min_brightness = v >= 20       # Not completely black
    
    skin_mask = warm_hue & min_saturation & min_brightness
    skin_ratio = np.sum(skin_mask) / skin_mask.size
    
    if skin_ratio < MIN_SKIN_RATIO:
        return False, f"Image does not contain sufficient skin-toned regions ({skin_ratio*100:.1f}% detected, minimum {MIN_SKIN_RATIO*100:.0f}% required). This does not appear to be a dermatoscopic photograph."
    
    return True, ""

# =============================================
# LAYER 2: Post-Model Confidence Check
# Method-aware thresholds — moderate balance between
# catching non-skin objects and accepting borderline lesions.
# =============================================

# Single Model
CONFIDENCE_THRESHOLD = 0.70
ENTROPY_THRESHOLD = 1.20
NV_CONFIDENCE_THRESHOLD = 0.85

# Ensemble (Weighted/Stacking)
ENSEMBLE_CONFIDENCE_THRESHOLD = 0.50
ENSEMBLE_ENTROPY_THRESHOLD = 1.40
ENSEMBLE_NV_CONFIDENCE_THRESHOLD = 0.70

# Rank-Based (Borda) — margin check only
RANK_MARGIN_THRESHOLD = 0.005

def is_valid_prediction(probs, method="single"):
    """Check if the model's output looks like a genuine skin lesion prediction.
    
    Uses method-aware thresholds:
    - Single model: standard confidence + entropy gates
    - Weighted/Stacking ensemble: lower confidence + entropy gates
    - Rank-Based (Borda): margin-based gate since max confidence is capped at ~28.6%
    """
    max_conf = np.max(probs)
    pred_idx = np.argmax(probs)
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    
    if method == "rank":
        sorted_probs = np.sort(probs)[::-1]
        margin = sorted_probs[0] - sorted_probs[1]
        if margin < RANK_MARGIN_THRESHOLD:
            return False, f"Failed Margin Check: The gap between the 1st and 2nd place prediction is only {margin*100:.2f}% (minimum {RANK_MARGIN_THRESHOLD*100:.2f}% required). The model is too confused.", max_conf, entropy
        return True, "", max_conf, entropy
    
    elif method == "ensemble":
        conf_thresh = ENSEMBLE_CONFIDENCE_THRESHOLD
        ent_thresh = ENSEMBLE_ENTROPY_THRESHOLD
        nv_thresh = ENSEMBLE_NV_CONFIDENCE_THRESHOLD
    else:
        conf_thresh = CONFIDENCE_THRESHOLD
        ent_thresh = ENTROPY_THRESHOLD
        nv_thresh = NV_CONFIDENCE_THRESHOLD
    
    # Gate 1: NV bias correction
    if CLASSES[pred_idx] == 'nv' and max_conf < nv_thresh:
        return False, f"Failed NV Bias Gate: Model predicted NV with {max_conf*100:.1f}% confidence, but {nv_thresh*100:.1f}% is required to prevent false positives.", max_conf, entropy
    
    # Gate 2: Confidence Threshold
    if max_conf < conf_thresh:
        return False, f"Failed Confidence Gate: Maximum confidence was {max_conf*100:.1f}%, which is below the required {conf_thresh*100:.1f}%.", max_conf, entropy
        
    # Gate 3: Shannon Entropy
    if entropy > ent_thresh:
        return False, f"Failed Entropy Gate: Shannon Entropy was {entropy:.2f}, which exceeds the maximum allowed {ent_thresh:.2f}. The probability is too spread out.", max_conf, entropy
        
    return True, "", max_conf, entropy

# Sidebar: Navigation & Author Info
with st.sidebar:
    st.title("Navigation")
    page = st.radio("Go to", ["Home (Overview)", "Diagnostic Tool"])
    
    st.markdown("---")
    
    if page == "Diagnostic Tool":
        st.markdown("### Configuration")
        model_options = []
        if available_models:
            model_options.extend(available_models)
            if len(available_models) > 1:
                model_options.append("Ensemble: Weighted Soft-Voting")
                model_options.append("Ensemble: Rank-Based Voting")
                if has_rf:
                    model_options.append("Ensemble: Stacking (Random Forest)")
                    
        if not model_options:
            st.error("No models found in the /models directory.")
            st.stop()
            
        selected_mode = st.selectbox("Select Inference Model", model_options)
        st.markdown("---")
    
    st.markdown("### Developer Information")
    st.markdown("**Anthony Opoku-Acheampong**")
    st.markdown("Student ID: 4245230003")
    st.markdown("BSc Data Science and Analytics")
    st.markdown("Final Year Project")

# ==========================================
# PAGE 1: HOME (LANDING PAGE)
# ==========================================
if page == "Home (Overview)":
    st.title("X-Skin: Advanced Dermatoscopic AI")
    st.markdown("Welcome to the X-Skin Diagnostic AI platform. This application leverages advanced Deep Learning and Ensemble techniques to classify dermatoscopic images into one of seven disease categories.")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### The Problem: Diagnostic Bottlenecks in West Africa")
        st.markdown("""
        While skin cancer incidence in West Africa is lower than in Western nations, it remains a critical public health challenge. In Ghana, conditions like Squamous Cell Carcinoma and Malignant Melanoma are predominant.
        * **Etiological Factors**: Unlike Western populations driven primarily by UV exposure, skin malignancies in West Africa are heavily associated with chronic ulcers, burns, albinism, and the use of hydroquinone-based skin bleaching agents.
        * **Late Presentation**: Due to a severe lack of specialized dermatologists, rural populations often present with late-stage malignancies, drastically reducing survival rates.
        * **Reference**: [World Health Organization (WHO) & Global Cancer Observatory (GCO) Ghana Fact Sheets](https://gco.iarc.who.int/today)
        """)
        st.info("The bottleneck is dermatological expertise. Automated AI diagnosis acts as a critical triage tool, enabling early detection and referral in regions where specialists are unavailable.")
        
    with col2:
        st.markdown("### The Solution: Deep Learning")
        st.markdown("""
        This Final Year Project addresses diagnostic bottlenecks by training multiple Convolutional Neural Networks (CNNs) on the **HAM10000 dataset**, a collection of 10,015 dermatoscopic images. 
        
        Rather than relying on a single model, this system employs **Mathematical Ensembling** (Stacking, Weighted Voting, and Rank-Based Voting) to dramatically reduce false-negative rates and improve diagnostic reliability across all disease classes.
        """)

    st.markdown("---")
    st.markdown("### The 7 Diagnostic Classes")
    st.markdown("The AI is trained to distinguish between the following seven categories. Note that differentiating early Melanoma (MEL) from an Atypical Nevus (NV) is highly complex even for trained dermatologists.")
    
    # Class descriptions
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Melanoma (MEL)**")
        st.markdown("A highly malignant skin cancer derived from melanocytes. Early detection is life-saving.")
        
        st.markdown("**2. Melanocytic Nevus (NV)**")
        st.markdown("Common, benign moles. This is the most common class in the real world and in our dataset.")
        
        st.markdown("**3. Basal Cell Carcinoma (BCC)**")
        st.markdown("The most common form of skin cancer. It grows slowly and rarely spreads, but can be locally destructive.")
        
        st.markdown("**4. Actinic Keratosis (AKIEC)**")
        st.markdown("Pre-cancerous skin lesions caused by sun damage. Can evolve into Squamous Cell Carcinoma.")
        
    with c2:
        st.markdown("**5. Benign Keratosis (BKL)**")
        st.markdown("A broad class that includes seborrheic keratoses and solar lentigines. Completely benign.")
        
        st.markdown("**6. Dermatofibroma (DF)**")
        st.markdown("A benign skin growth that often appears after minor trauma like a bug bite. Very rare in our dataset.")
        
        st.markdown("**7. Vascular Lesions (VASC)**")
        st.markdown("Benign anomalies of the blood vessels, such as cherry angiomas. Usually dark red or purple.")

# ==========================================
# PAGE 2: DIAGNOSTIC TOOL
# ==========================================
elif page == "Diagnostic Tool":
    st.title("Dermatoscopic Image Analysis")
    st.markdown("Upload a dermatoscopic image or use your device camera to receive an AI-assisted diagnostic evaluation.")

    input_method = st.radio("Choose Input Method", ["Upload Image", "Use Camera"], horizontal=True)

    image_file = None
    if input_method == "Upload Image":
        image_file = st.file_uploader("Upload Image (JPG/PNG)", type=['jpg', 'jpeg', 'png'])
    else:
        image_file = st.camera_input("Take a picture")

    if image_file is not None:
        image = Image.open(image_file)
        st.image(image, caption="Input Image", width=300)
        
        if st.button("Analyze Image", type="primary"):
            with st.spinner("Analyzing image features..."):
                try:
                    # 0. Pre-Model Image Sanity Check (Layer 1)
                    img_valid, img_reason = is_valid_image(image)
                    if not img_valid:
                        st.error("**Image Rejected: Not a Valid Input**")
                        st.markdown(f"""
                        {img_reason}
                        
                        **Please ensure:**
                        * The image is a close-up dermatoscopic photograph of a skin lesion.
                        * The image is well-lit and in focus.
                        * The lesion is clearly visible and centered in the frame.
                        """)
                        st.stop()
                    
                    # 1. Inference Logic
                    if selected_mode in available_models:
                        probs, raw_array = engine.predict_single_model(image, selected_mode)
                    elif selected_mode == "Ensemble: Weighted Soft-Voting":
                        probs = engine.predict_weighted_voting(image)
                    elif selected_mode == "Ensemble: Rank-Based Voting":
                        probs = engine.predict_rank_based(image)
                    elif selected_mode == "Ensemble: Stacking (Random Forest)":
                        probs = engine.predict_stacking(image)
                    
                    # 2. OOD Rejection Gate
                    if selected_mode in available_models:
                        ood_method = "single"
                    elif selected_mode == "Ensemble: Rank-Based Voting":
                        ood_method = "rank"
                    else:
                        ood_method = "ensemble"
                    is_valid, reject_reason, max_conf, entropy = is_valid_prediction(probs, method=ood_method)
                    
                    if not is_valid:
                        # If it passed Layer 1 but failed Layer 2, it is likely a highly atypical lesion causing model confusion.
                        st.error("**Image Rejected: Clinical Ambiguity / Low Confidence**")
                        st.warning(f"**Diagnostic System Log:** {reject_reason}")
                        st.markdown(f"""
                        The image appears to be a valid skin lesion, but the AI is dangerously uncertain about the diagnosis. 
                        In a clinical setting, an AI must not guess. Because the model's confidence is only {max_conf*100:.1f}% 
                        and its entropy is {entropy:.2f}, this lesion requires a physical biopsy or evaluation by a human dermatologist.
                        """)
                        
                        st.markdown("""
                        **Please ensure:**
                        * The image is a close-up dermatoscopic photograph of a skin lesion.
                        * The image is well-lit and in focus.
                        * The lesion is clearly visible and centered in the frame.
                        """)
                    else:
                        # 3. XAI Logic (Grad-CAM)
                        is_ensemble = selected_mode not in available_models
                        
                        if is_ensemble:
                            # Generate Grad-CAM from ALL models for ensemble explainability
                            model_heatmaps = {}
                            model_overlays = {}
                            all_heatmaps = []
                            
                            # Display-friendly names
                            display_names = {
                                "vgg16_best": "VGG16",
                                "resnet50_final": "ResNet50",
                                "mobilenetv2_final": "MobileNetV2",
                                "efficientnetb0_best": "EfficientNetB0"
                            }
                            
                            for model_name in available_models:
                                processed_img, raw_array = engine.preprocess_image(image, model_name)
                                model_obj = engine._get_or_load_model(model_name)
                                heatmap = make_gradcam_heatmap(processed_img, model_obj)
                                overlay = overlay_heatmap(raw_array, heatmap)
                                
                                friendly_name = display_names.get(model_name, model_name)
                                model_heatmaps[friendly_name] = heatmap
                                model_overlays[friendly_name] = overlay
                                # Resize heatmap to common size for averaging
                                all_heatmaps.append(cv2.resize(heatmap, (224, 224)))
                            
                            # Compute pixel-averaged ensemble heatmap
                            avg_heatmap = np.mean(np.array(all_heatmaps), axis=0)
                            avg_overlay = overlay_heatmap(raw_array, avg_heatmap)
                        else:
                            # Single model: one heatmap
                            processed_img, raw_array = engine.preprocess_image(image, selected_mode)
                            xai_model = engine._get_or_load_model(selected_mode)
                            heatmap = make_gradcam_heatmap(processed_img, xai_model)
                            overlay = overlay_heatmap(raw_array, heatmap)
                        
                        # Results UI (Tabs)
                        tab_diag, tab_prob, tab_xai, tab_impact = st.tabs(["Diagnosis", "Probabilities", "Explainability (Grad-CAM)", "Project Impact"])
                        
                        with tab_diag:
                            pred_idx = np.argmax(probs)
                            pred_class = CLASSES[pred_idx].upper()
                            confidence = probs[pred_idx] * 100
                            
                            st.markdown(f"### Primary Diagnosis: **{pred_class}**")
                            st.progress(int(confidence))
                            st.markdown(f"**Confidence**: {confidence:.2f}%")
                            
                            if confidence < 75.0:
                                st.warning("Low confidence prediction. Clinical correlation is strongly advised.")
                                
                        with tab_prob:
                            df_probs = pd.DataFrame({'Class': [c.upper() for c in CLASSES], 'Probability': probs * 100})
                            fig = px.bar(df_probs, x='Class', y='Probability', 
                                         title="Class Probability Distribution",
                                         labels={'Probability': 'Confidence (%)'},
                                         color='Probability', color_continuous_scale='Blues')
                            st.plotly_chart(fig, use_container_width=True)
                            
                        with tab_xai:
                            st.markdown("### Gradient-weighted Class Activation Mapping (Grad-CAM)")
                            st.markdown("The heatmap highlights the specific pixel regions each CNN focused on to make its prediction. **Red = high activation**.")
                            
                            if is_ensemble:
                                # Show averaged ensemble heatmap first
                                st.markdown("#### 🔬 Ensemble Attention (Pixel-Averaged)")
                                st.markdown("This heatmap averages the attention of all four CNNs into a single collective view of what the ensemble focused on.")
                                st.image(avg_overlay, caption="Ensemble Averaged Grad-CAM", width=400)
                                
                                st.markdown("---")
                                
                                # Show individual model heatmaps side-by-side
                                st.markdown("#### 🧠 Individual Model Attention Maps")
                                st.markdown("Each model may focus on different features. Comparing them reveals which visual patterns each architecture prioritizes.")
                                
                                names = list(model_overlays.keys())
                                # Display in rows of 2
                                for i in range(0, len(names), 2):
                                    cols = st.columns(2)
                                    for j, col in enumerate(cols):
                                        if i + j < len(names):
                                            name = names[i + j]
                                            with col:
                                                st.image(model_overlays[name], caption=f"{name} Grad-CAM", width=300)
                            else:
                                st.image(overlay, caption=f"Grad-CAM overlay — {selected_mode}", width=400)
                            
                        with tab_impact:
                            st.markdown("### Project Context and Clinical Impact")
                            st.markdown("""
                            **The Problem Statement**
                            Skin cancer is highly treatable if detected early, but dermatological expertise is not universally accessible. Furthermore, visual diagnosis of lesions like Melanoma vs. Atypical Nevi is highly complex, even for trained specialists.
                            
                            **The X-Skin Solution**
                            This project utilizes advanced Deep Learning architectures to provide an automated, highly accurate "second opinion". By deploying advanced Ensemble Methods, the system drastically reduces the false-negative rate associated with single-model architectures.
                            
                            **Pros of this Architecture**:
                            * **High Accuracy**: Ensemble methods (like the Random Forest Stacking technique) resolve inter-class ambiguities by learning from the collective strengths of four distinct neural networks.
                            * **Explainability**: The integration of Grad-CAM ensures the model is not a "black box". Doctors can visually verify that the AI is analyzing pathological features (like borders and color asymmetry) rather than background noise.
                            * **Mobile Deployment**: The architecture is designed with mobile endpoints in mind, utilizing lightweight models (MobileNetV2) for fast triage.
                            
                            **Cons & Limitations**:
                            * **Compute Heavy**: The full Stacking Ensemble requires significant RAM to load four CNNs into memory.
                            * **Clinical Data Vacuum**: The model currently operates purely on visual data, omitting critical patient metadata (Age, Sex, Anatomical Location) which would further improve diagnostic accuracy.
                            """)

                except Exception as e:
                    st.error(f"An error occurred during analysis: {str(e)}")
