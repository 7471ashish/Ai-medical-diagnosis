# AI Multi-Disease Medical Diagnostic System

An AI-powered web app that screens medical images for **three conditions** using fine-tuned **EfficientNetB0** deep learning models, and explains every prediction with **Grad-CAM** heatmaps.

**[Live Demo (Hugging Face Spaces)](https://huggingface.co/spaces/Ashish7471/ai-medical-diagnosis)** | **[GitHub](https://github.com/7471ashish/Ai-medical-diagnosis)**

> **Disclaimer:** This project is for educational and research purposes only. It is **not** a medical device and must not be used for real diagnosis or treatment decisions. Always consult a qualified doctor.

---

## Features

- **Three diagnostic models in one app:** brain tumor (MRI), pneumonia (chest X-ray) and skin disease (skin images).
- **Explainable AI:** Grad-CAM heatmaps show which image regions influenced the prediction.
- **Confidence and Top-K results:** prediction confidence, a Top-K probability table and a bar chart.
- **Adjustable overlay:** sidebar controls for model choice, Grad-CAM on/off, overlay intensity and Top-K.
- **Downloadable report:** save the prediction result as a `.txt` file.
- **Fast inference:** models are cached with `st.cache_resource` so they load only once.

## Models and Results

| Model | Task | Classes | Validation accuracy |
|---|---|---|---|
| Brain Tumor | MRI classification | glioma, meningioma, notumor, pituitary | ~95% (7,200 MRI images) |
| Pneumonia | Chest X-ray classification | NORMAL, PNEUMONIA | 98.18% |
| Skin Disease | Skin lesion classification | 10 classes (see below) | N/A |

**Skin disease classes:** Eczema, Melanoma, Atopic Dermatitis, Basal Cell Carcinoma (BCC), Melanocytic Nevi (NV), Benign Keratosis-like Lesions, Psoriasis / Lichen Planus, Seborrheic Keratoses, Tinea / Ringworm / Candidiasis, Warts / Molluscum and other Viral Infections.

## How It Works

1. **Transfer learning:** each model is a fine-tuned **EfficientNetB0** (3 separate models).
2. **Training:** data augmentation and `EarlyStopping` to reduce overfitting.
3. **Preprocessing:** images are converted to RGB, resized to **224 x 224** and passed through EfficientNet's `preprocess_input`.
4. **Explainability:** Grad-CAM is computed with TensorFlow `GradientTape` on the last convolutional layer (`top_conv`). The heatmap is normalized and overlaid on the input image.

## Tech Stack

Python, TensorFlow / Keras, EfficientNetB0, Grad-CAM, Streamlit, NumPy, Pandas, Matplotlib, OpenCV, Pillow, scikit-learn, Hugging Face Spaces.

## Project Structure

```
Ai-medical-diagnosis/
├── app.py              # Streamlit app (UI, prediction, Grad-CAM)
├── requirements.txt    # Python dependencies
└── models/
    ├── brain_tumor.keras
    ├── pneumonia.keras
    └── skin_disease.keras
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/7471ashish/Ai-medical-diagnosis.git
cd Ai-medical-diagnosis
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Usage

1. Pick a model (Brain Tumor, Pneumonia or Skin Disease) in the sidebar.
2. Open the **Predict** tab and upload an image (JPG or PNG).
3. View the predicted class, confidence score and Top-K probabilities.
4. Turn on **Grad-CAM** to see the heatmap and adjust its overlay intensity.
5. Download the result as a text report.

The **About this model** tab lists the classes for the selected model and explains Grad-CAM.

## Deployment

The app is deployed on **Hugging Face Spaces** using Streamlit.

## Future Improvements

- Add more diseases and larger, more diverse datasets.
- Report precision, recall, F1-score and confusion matrices for each model.
- Add model calibration and uncertainty estimates.
- Export results as a PDF report.

## Author

**Ashish Bansal**, B.Tech Information Technology, IIIT Una
[GitHub](https://github.com/7471ashish) | [LinkedIn](https://www.linkedin.com/in/ashish-bansal-28147b2a4/)
