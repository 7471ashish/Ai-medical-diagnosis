"""
Interactive Streamlit app: Brain Tumor / Pneumonia / Skin Disease classifier
with prediction, confidence breakdown, and Grad-CAM explainability.

Run with:
    streamlit run app.py

Expected folder structure:
    app.py
    models/
        brain_tumor.keras
        pneumonia.keras
        skin_disease.keras
"""

import io
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
import matplotlib.cm as cm
from PIL import Image
import pandas as pd
from tensorflow.keras.applications.efficientnet import preprocess_input
import matplotlib as mpl

# CONFIG
IMAGE_SIZE = (224, 224)

MODEL_CONFIG = {
    "Brain Tumor": {
        "path": "models/brain_tumor.keras",
        "class_names": ["glioma", "meningioma", "notumor", "pituitary"],  # confirm against train_dataset.class_names
        "icon": "🧠",
        "description": "Classifies MRI brain scans into glioma, meningioma, no tumor, or pituitary tumor.",
    },
    "Pneumonia": {
        "path": "models/pneumonia.keras",
        "class_names": ["NORMAL", "PNEUMONIA"],  # confirm against train_dataset.class_names
        "icon": "🫁",
        "description": "Classifies chest X-rays as Normal or Pneumonia.",
    },
    "Skin Disease": {
        "path": "models/skin_disease.keras",
        "class_names": [
            "1. Eczema","10. Warts Molluscum and other Viral Infections", "2. Melanoma", "3. Atopic Dermatitis",
            "4. Basal Cell Carcinoma (BCC)", "5. Melanocytic Nevi (NV)",
            "6. Benign Keratosis-like Lesions", "7. Psoriasis pictures Lichen Planus",
            "8. Seborrheic Keratoses", "9. Tinea Ringworm Candidiasis",
            # "10. Warts Molluscum and other Viral Infections",
        ],  # IMPORTANT: must match train_dataset.class_names order exactly
        "icon": "🩹",
        "description": "Classifies skin lesion images into 10 common skin conditions.",
    },
}

BASE_MODEL_LAYER_NAME = "efficientnetb0"  # verify with model.summary()
LAST_CONV_LAYER_NAME = "top_conv"          # EfficientNetB0's last conv layer



# MODEL LOADING (cached)
@st.cache_resource
def load_model(model_path):
    return keras.models.load_model(
        model_path,
        custom_objects={"preprocess_input": preprocess_input},
        safe_mode=False
    )



# PREPROCESSING
def preprocess_image(pil_image, image_size=IMAGE_SIZE):
    img = pil_image.convert("RGB").resize(image_size)
    img_array = keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array, img


# GRAD-CAM
def make_gradcam_heatmap(img_array, model, base_model_layer_name, last_conv_layer_name, pred_index=None):
    base_model = model.get_layer(base_model_layer_name)
    last_conv_layer = base_model.get_layer(last_conv_layer_name)

    # base_model Functional hai, isliye .output reliably kaam karta hai
    conv_and_base_output_model = keras.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    img_tensor = tf.convert_to_tensor(img_array)

    # Model ke layers list mein base_model ke baad wale layers (head) dhoondo
    head_layers = []
    found_base = False
    for layer in model.layers:
        if layer is base_model:
            found_base = True
            continue
        if found_base:
            head_layers.append(layer)

    with tf.GradientTape() as tape:
        conv_outputs, base_out = conv_and_base_output_model(img_tensor, training=False)
        tape.watch(conv_outputs)

        x = base_out
        for layer in head_layers:
            x = layer(x, training=False)
        predictions = x

        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index)

def overlay_gradcam(pil_image, heatmap, alpha=0.4):
    img = keras.utils.img_to_array(pil_image.resize(IMAGE_SIZE))

    heatmap_uint8 = np.uint8(255 * heatmap)
    jet = mpl.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_uint8]

    jet_heatmap = keras.utils.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = keras.utils.img_to_array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255)
    return keras.utils.array_to_img(superimposed_img)



# PAGE SETUP
st.set_page_config(page_title="Medical Image Classifier", page_icon="🩺", layout="wide")

# ---- Sidebar (navigation + settings) ----
with st.sidebar:
    st.title("🩺 Model Settings")
    task = st.selectbox(
        "Choose a model",
        list(MODEL_CONFIG.keys()),
        format_func=lambda x: f"{MODEL_CONFIG[x]['icon']} {x}",
    )
    config = MODEL_CONFIG[task]
    st.caption(config["description"])

    st.divider()
    show_gradcam = st.toggle("Show Grad-CAM heatmap", value=True)
    gradcam_alpha = st.slider("Grad-CAM overlay intensity", 0.1, 0.9, 0.4, 0.05)
    top_k = st.slider("Show top-K predictions", 1, min(5, len(config["class_names"])), min(3, len(config["class_names"])))

    st.divider()
    st.caption("⚠️ This tool is for educational/demo purposes only and is not a substitute for professional medical diagnosis.")

st.title(f"{config['icon']} {task} Classifier")
st.write(config["description"])


# MAIN INTERACTION
tab1, tab2 = st.tabs(["🔍 Predict", "ℹ️ About this model"])

with tab2:
    st.subheader("Classes this model recognizes")
    for i, name in enumerate(config["class_names"]):
        st.write(f"**{i}.** {name}")
    st.subheader("How Grad-CAM works")
    st.write(
        "Grad-CAM highlights the regions of the image that most influenced the model's prediction. "
        "Warmer colors (red/yellow) indicate areas the model focused on most; cooler colors (blue) "
        "indicate areas that had little influence on the decision."
    )

with tab1:
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        pil_image = Image.open(io.BytesIO(uploaded_file.read()))

        col_img, col_result = st.columns([1, 1.3])

        with col_img:
            st.image(pil_image, caption="Uploaded Image", use_container_width=True)

        with st.spinner("Loading model..."):
            model = load_model(config["path"])

        img_array, resized_img = preprocess_image(pil_image)

        with st.spinner("Running prediction..."):
            predictions = model.predict(img_array, verbose=0)[0]

        pred_idx = int(np.argmax(predictions))
        pred_class = config["class_names"][pred_idx]
        confidence = float(predictions[pred_idx]) * 100

        with col_result:
            st.subheader("Prediction")
            st.success(f"**{pred_class}**")
            st.metric("Confidence", f"{confidence:.2f}%")
            st.progress(min(int(confidence), 100))

            st.subheader(f"Top {top_k} Predictions")
            df = pd.DataFrame({
                "Class": config["class_names"],
                "Probability": predictions,
            }).sort_values("Probability", ascending=False).head(top_k)
            df["Probability"] = df["Probability"] * 100
            st.dataframe(
                df.style.format({"Probability": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True,
            )
            st.bar_chart(df.set_index("Class")["Probability"])

        # ---- Grad-CAM section ----
        if show_gradcam:
            st.divider()
            st.subheader("🔥 Grad-CAM: Where is the model looking?")
            with st.spinner("Generating Grad-CAM..."):
                try:
                    heatmap, _ = make_gradcam_heatmap(
                        img_array, model, BASE_MODEL_LAYER_NAME, LAST_CONV_LAYER_NAME, pred_index=pred_idx
                    )
                    overlayed = overlay_gradcam(resized_img, heatmap, alpha=gradcam_alpha)

                    gc1, gc2 = st.columns(2)
                    with gc1:
                        st.image(resized_img, caption="Original (resized)", use_container_width=True)
                    with gc2:
                        st.image(overlayed, caption="Grad-CAM Overlay", use_container_width=True)

                    st.caption(
                        "Red/yellow regions had the strongest influence on the predicted class. "
                        "Use this to sanity-check whether the model is focusing on medically relevant areas."
                    )
                except Exception as e:
                    st.warning(f"Grad-CAM could not be generated: {e}")
                    st.info(
                        "Run `model.summary()` and confirm the exact names of the base model layer "
                        "and its last convolutional layer, then update BASE_MODEL_LAYER_NAME / "
                        "LAST_CONV_LAYER_NAME at the top of this script."
                    )

        # ---- Downloadable report ----
        st.divider()
        report = f"""Medical Image Classification Report
=====================================
Model: {task}
Prediction: {pred_class}
Confidence: {confidence:.2f}%

Top {top_k} predictions:
{df.to_string(index=False)}

Disclaimer: This tool is for educational/demo purposes only and is not
a substitute for professional medical diagnosis.
"""
        st.download_button(
            "📄 Download report (.txt)",
            data=report,
            file_name=f"{task.lower().replace(' ', '_')}_report.txt",
            mime="text/plain",
        )

    else:
        st.info("Upload an image above to get a prediction.")