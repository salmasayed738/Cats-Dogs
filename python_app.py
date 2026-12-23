import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


st.set_page_config(page_title="PetClassifier", page_icon="🐾", layout="wide")
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False



if st.session_state.dark_mode:
    BG = "#101827"
    CARD = "#1F2937"
    TEXT = "#FFFFFF"
else:
    BG = "#F3F7FF"
    CARD = "#FFFFFF"
    TEXT = "#08163F"
# THEME COLORS
if st.session_state.dark_mode:
    BG = "#101827"
    CARD = "#1F2937"
    TEXT = "#FFFFFF"
    UPLOAD = "#273449"
else:
    BG = "#F3F7FF"
    CARD = "#FFFFFF"
    TEXT = "#08163F"
    UPLOAD = "#FFFFFF"

# COMPLETE WEBSITE CSS

CSS = f"""<style>

/* PAGE BACKGROUND */
.stApp {{
    background: {BG};
    min-height: 100vh;
    color: {TEXT};
}}

/* FULL WIDTH PAGE */
.block-container {{
    max-width: 100% !important;
    padding: 0 35px 35px !important;
}}

/* HIDE STREAMLIT HEADER */
header[data-testid="stHeader"] {{
    display: none;
}}

/* NAVBAR */
.nav {{
    display: flex;
    width: 100%;
    box-sizing: border-box;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    padding: 8px 35px 15px;
    margin: 0 !important;
    font-size: 22px;
    font-weight: 800;
    color: {TEXT};
}}

.nav span {{
    font-size: 17px;
}}

.nav .brand {{
    font-size: 32px;
    font-weight: 900;
}}

/* HEADINGS */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp p {{
    color: {TEXT};
}}

.blue {{
    color: #1463d8;
}}

.hero {{
    font-size: clamp(35px, 5vw, 62px);
    font-weight: 900;
    color: {TEXT};
    margin: 100px 0 10px;
}}

/* IMAGE UPLOADER */
[data-testid="stFileUploader"] {{
    max-width: 750px;
    background: #E0E0E0;
    border: 2px dashed #1463d8;
    border-radius: 16px;
    padding: 12px 18px;
}}

[data-testid="stFileUploader"] section {{
    padding: 5px;
}}

[data-testid="stFileUploader"] button {{
    font-size: 13px !important;
    padding: 5px 12px !important;
    [data-testid="stFileUploader"] button 
    background-color: #808080 !important;
    color: white !important;
    border: 1px solid #A0A0A0 !important;
    border-radius: 10px !important;
    
}}

/* RESULT CARD */
.result {{
    background: {CARD};
    border-radius: 20px;
    padding: 22px;
    text-align: center;
    color: {TEXT};
    max-width: 750px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.06);
}}

.result h3,
.result p {{
    color: {TEXT};
}}

.name {{
    font-size: 42px;
    font-weight: 900;
}}

.pct {{
    font-size: 32px;
    font-weight: 900;
    color: #1463d8;
}}

/* CONFIDENCE BAR */
.bar {{
    background: #d5e1f8;
    border-radius: 9px;
    height: 14px;
    overflow: hidden;
}}

.bar div {{
    background: #1463d8;
    border-radius: 9px;
    height: 14px;
}}

/* FEATURE CARDS */
.cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit,minmax(190px,1fr));
    gap: 16px;
    margin-top: 28px;
}}

.card {{
    background: {CARD};
    border-radius: 18px;
    padding: 20px;
    color: {TEXT};
}}

/* BUTTONS */
div[data-testid="stButton"] > button {{
    width: auto !important;
    min-height: 35px;
    padding: 7px 16px;
    font-size: 14px;
    border-radius: 10px;
    font-weight: 700;
}}
/* DARK MODE BUTTON */
div[data-testid="stButton"] > button {{
    background-color: #808080 !important;
    color: white !important;
    border: 1px solid #A0A0A0 !important;
    border-radius: 10px !important;
}}

div[data-testid="stButton"] > button:hover {{
    background-color: #666666 !important;
    color: white !important;
}}

/* FOOTER */
.foot {{
    background: #1463d8;
    color: white !important;
    border-radius: 14px;
    padding: 16px;
    text-align: center;
    margin-top: 28px;
    width: 100%;
}}

/* RESPONSIVE */
@media (max-width: 768px) {{
    .block-container {{
        padding: 0 15px 25px !important;
    }}

    .nav {{
        padding: 18px 10px;
    }}

    .nav .brand {{
        font-size: 25px;
    }}

    .hero {{
        font-size: 34px;
    }}

    .name {{
        font-size: 32px;
    }}
}}

</style>"""


st.markdown(CSS, unsafe_allow_html=True)


MODEL_PATH = "cats_dogs_model.keras"
IMG_SIZE = 150

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def predict(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    x = np.array(img, dtype="float32") / 255.0
    x = np.expand_dims(x, axis=0)

    prediction = load_model().predict(x, verbose=0)[0][0]

    if prediction >= 0.5:
        return "Dog", float(prediction)
    else:
        return "Cat", float(1 - prediction)

# NAVBAR
nav_left, nav_middle, nav_right = st.columns([2.2, 7, 1.2])

with nav_left:
    st.markdown(
        '<div style="font-size:30px;font-weight:900;padding-top:5px;">'
        '🐾 Pet<span style="color:#1463d8;">Classifier</span></div>',
        unsafe_allow_html=True
    )

with nav_middle:
    st.markdown(
        """
        <div style="text-align:right;font-size:21px;font-weight:800;padding-top:14px;white-space:nowrap;">
        🏠 Home &nbsp;&nbsp; ℹ️ About &nbsp;&nbsp; ⚙️ How It Works &nbsp;&nbsp; ✉️ Contact
        </div>
        """,
        unsafe_allow_html=True
    )

with nav_right:
    if st.button(
        "☀️ Light" if st.session_state.dark_mode else "🌙 Dark",
        key="theme_toggle"
    ):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

st.markdown(
    '<div class="hero">Cats &amp; Dogs '
    '<span class="blue">Classifier</span> 🐶🐱</div>',
    unsafe_allow_html=True
)

st.markdown("### Upload an image and let AI identify your beloved pet 💙")

left, right = st.columns(2, gap="large")
with left:
    file = st.file_uploader("☁️ Upload Image (drag & drop)", type=["jpg", "jpeg", "png"])

with right:
    if file is None:
        st.markdown('<div class="result"><h3>✅ Prediction Result</h3><p>ارفع صورة عشان تظهر النتيجة</p></div>',
                    unsafe_allow_html=True)
    else:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        st.image(img, width=320)
        with st.spinner("Analyzing..."):
            label, conf = predict(img)
        if label is None:
            st.warning("مش باين إن دي قطة أو كلب، جرّب صورة أوضح.")
        else:
            icon = "🐶" if label == "Dog" else "🐱"
            st.markdown(f'<div class="result"><div class="name">{icon} {label}</div>'
                        f'<div>Confidence: <span class="pct">{conf:.1%}</span></div>'
                        f'<div class="bar"><div style="width:{conf:.1%}"></div></div>'
                        f'<h3>💡 It\'s a {label}! 💙</h3></div>', unsafe_allow_html=True)

cards = [("⚡ Fast & Accurate", "Get instant results"), ("🛡️ Easy to Use", "Just upload and let AI work"),
         ("⭐ Reliable AI", "Powered by Deep Learning"), ("💙 Pet Friendly", "Because we love pets!")]
html = "".join(f'<div class="card"><b>{t}</b><br>{d}</div>' for t, d in cards)
st.markdown(f'<div class="cards">{html}</div>'
            '<div class="foot">🐾 PetClassifier | Smarter AI for a Happier Pet World ❤️</div>',
            unsafe_allow_html=True)