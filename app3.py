"""
✨ Handwritten Digit Recognizer — ANN/CNN Final Project
Run with:  streamlit run app.py
Requires:  streamlit, tensorflow, numpy, pillow, streamlit-drawable-canvas, matplotlib
Install:   pip install streamlit tensorflow numpy pillow streamlit-drawable-canvas matplotlib
"""

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import tensorflow as tf

# ------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Digit Recognizer AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# CUSTOM CSS — colorful, modern UI
# ------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* App background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #f5f5f5;
}

/* Hide default streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Hero banner */
.hero {
    background: linear-gradient(120deg, #ff6a88 0%, #ff9a44 50%, #ffd452 100%);
    padding: 34px 40px;
    border-radius: 20px;
    margin-bottom: 28px;
    box-shadow: 0 12px 35px rgba(255, 106, 136, 0.35);
    text-align: center;
}
.hero h1 {
    color: #1c1c1c;
    font-size: 2.6rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero p {
    color: #2b2b2b;
    font-size: 1.05rem;
    margin-top: 8px;
    font-weight: 500;
}

/* Section / glass cards */
.glass-card {
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 18px;
    padding: 24px 26px;
    margin-bottom: 20px;
    box-shadow: 0 8px 28px rgba(0,0,0,0.25);
}

.card-title {
    font-size: 1.15rem;
    font-weight: 700;
    background: linear-gradient(90deg, #7f5af0, #2cb67d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 12px;
}

/* Prediction result box */
.result-box {
    text-align: center;
    padding: 28px 10px;
    border-radius: 20px;
    background: linear-gradient(135deg, #2cb67d 0%, #16a085 100%);
    box-shadow: 0 10px 30px rgba(44, 182, 125, 0.4);
    margin-top: 10px;
}
.result-number {
    font-size: 5rem;
    font-weight: 800;
    color: white;
    line-height: 1;
    text-shadow: 0 4px 12px rgba(0,0,0,0.3);
}
.result-label {
    color: rgba(255,255,255,0.9);
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-top: 6px;
}
.confidence-pill {
    display: inline-block;
    margin-top: 14px;
    padding: 6px 18px;
    background: rgba(255,255,255,0.2);
    border-radius: 999px;
    color: white;
    font-weight: 600;
    font-size: 0.95rem;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] * {
    color: #eaeaea !important;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #7f5af0, #2cb67d);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 24px;
    font-weight: 600;
    font-size: 1rem;
    box-shadow: 0 6px 18px rgba(127, 90, 240, 0.4);
    transition: transform 0.15s ease;
}
.stButton>button:hover {
    transform: translateY(-2px) scale(1.02);
    box-shadow: 0 10px 24px rgba(127, 90, 240, 0.55);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.06);
    border-radius: 10px 10px 0 0;
    padding: 10px 20px;
    color: #eaeaea;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #7f5af0, #2cb67d) !important;
    color: white !important;
}

/* Metric-like footer badges */
.footer-badge {
    text-align:center;
    padding: 14px;
    border-radius: 14px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# HERO HEADER
# ------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🧠 Handwritten Digit Recognizer</h1>
    <p>ANN / CNN Final Project &nbsp;•&nbsp; Draw or upload a digit (0-9) and let the neural network predict it in real time</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# LOAD MODEL (cached)
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("my_model.h5")

with st.spinner("Loading trained CNN model..."):
    try:
        model = load_model()
        model_loaded = True
    except Exception as e:
        model_loaded = False
        model_error = str(e)

# ------------------------------------------------------------------
# SIDEBAR — Project Info
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📋 Project Info")
    st.markdown("---")
    st.markdown("**Model:** CNN (Conv2D + Dense)")
    st.markdown("**Dataset:** MNIST (28×28 grayscale digits)")
    st.markdown("**Classes:** 0 – 9")
    st.markdown("**Input shape:** (28, 28, 1)")
    st.markdown("---")
    st.markdown("### ⚙️ How it works")
    st.markdown("""
    1. Draw a digit or upload an image
    2. Image is resized to 28×28 and normalized
    3. CNN predicts probabilities for each digit
    4. Highest probability = final prediction
    """)
    st.markdown("---")
    if model_loaded:
        st.success("✅ Model loaded successfully")
    else:
        st.error("❌ Model failed to load")

# ------------------------------------------------------------------
# HELPER — preprocess & predict
# ------------------------------------------------------------------
def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a (1,28,28,1) normalized array, MNIST-style (white digit on black)."""
    img = pil_img.convert("L")                 # grayscale
    img = ImageOps.invert(img) if np.array(img).mean() > 127 else img  # ensure white digit / black bg
    img = img.resize((28, 28))
    arr = np.array(img).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr, img

def predict(arr: np.ndarray):
    preds = model.predict(arr, verbose=0)[0]
    digit = int(np.argmax(preds))
    confidence = float(np.max(preds)) * 100
    return digit, confidence, preds

# ------------------------------------------------------------------
# MAIN TABS
# ------------------------------------------------------------------
tab1, tab2 = st.tabs(["✏️ Draw a Digit", "📁 Upload an Image"])

# ---------------- TAB 1: DRAW ----------------
with tab1:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<div class="glass-card"><div class="card-title">🎨 Drawing Canvas</div>', unsafe_allow_html=True)
        try:
            from streamlit_drawable_canvas import st_canvas
            canvas_result = st_canvas(
                fill_color="rgba(255,255,255,1)",
                stroke_width=18,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key="canvas",
            )
        except ModuleNotFoundError:
            canvas_result = None
            st.warning("Install `streamlit-drawable-canvas` to enable drawing:\n\n`pip install streamlit-drawable-canvas`")
        st.markdown('</div>', unsafe_allow_html=True)
        predict_draw = st.button("🔮 Predict Drawn Digit", use_container_width=True)

    with col2:
        st.markdown('<div class="glass-card"><div class="card-title">📊 Prediction Result</div>', unsafe_allow_html=True)
        if predict_draw and model_loaded and canvas_result is not None and canvas_result.image_data is not None:
            pil_img = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA").convert("L")
            arr = np.array(pil_img).astype("float32") / 255.0
            arr = np.array(Image.fromarray((arr * 255).astype("uint8")).resize((28, 28))).astype("float32") / 255.0
            arr = arr.reshape(1, 28, 28, 1)
            digit, confidence, preds = predict(arr)

            st.markdown(f"""
            <div class="result-box">
                <div class="result-number">{digit}</div>
                <div class="result-label">Predicted Digit</div>
                <div class="confidence-pill">Confidence: {confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Class Probabilities")
            st.bar_chart({"Probability": preds}, color="#2cb67d")
        else:
            st.info("Draw a digit on the canvas and click **Predict Drawn Digit** to see the result here.")
        st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 2: UPLOAD ----------------
with tab2:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<div class="glass-card"><div class="card-title">📁 Upload Image</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Choose an image (digit 0-9)", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded Image", width=220)
        st.markdown('</div>', unsafe_allow_html=True)
        predict_upload = st.button("🔮 Predict Uploaded Digit", use_container_width=True)

    with col2:
        st.markdown('<div class="glass-card"><div class="card-title">📊 Prediction Result</div>', unsafe_allow_html=True)
        if predict_upload and model_loaded and uploaded_file is not None:
            pil_img = Image.open(uploaded_file)
            arr, processed_img = preprocess_image(pil_img)
            digit, confidence, preds = predict(arr)

            st.markdown(f"""
            <div class="result-box">
                <div class="result-number">{digit}</div>
                <div class="result-label">Predicted Digit</div>
                <div class="confidence-pill">Confidence: {confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Class Probabilities")
            st.bar_chart({"Probability": preds}, color="#7f5af0")

            with st.expander("🔍 See preprocessed 28×28 image fed to the model"):
                st.image(processed_img.resize((140, 140)), caption="Model input (28×28 grayscale)")
        else:
            st.info("Upload an image and click **Predict Uploaded Digit** to see the result here.")
        st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
f1, f2, f3 = st.columns(3)
with f1:
    st.markdown('<div class="footer-badge">🏗️ <b>Architecture</b><br>CNN (Conv2D + MaxPool + Dense)</div>', unsafe_allow_html=True)
with f2:
    st.markdown('<div class="footer-badge">📚 <b>Trained On</b><br>60,000 MNIST images</div>', unsafe_allow_html=True)
with f3:
    st.markdown('<div class="footer-badge">🎯 <b>Task</b><br>Multiclass Digit Classification (0-9)</div>', unsafe_allow_html=True)

if not model_loaded:
    st.error(f"Model could not be loaded: {model_error}\n\nMake sure `my_model.h5` is in the same folder as this app.")
