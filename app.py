import streamlit as st
from deepface import DeepFace
from PIL import Image
import tempfile
import cv2
import numpy as np

st.set_page_config(page_title="Telugu Mood AI", layout="wide")
st.title("🎭 Telugu Mood-Based Music & Quote Recommender")

# Telugu Songs
music_map = {
    "happy": "https://youtu.be/riUBONxLABg",
    "sad": "https://youtu.be/9RbQwW1B9AI",
    "angry": "https://youtu.be/Zq8K-koj_TQ",
    "surprise": "https://youtu.be/jLsVIXyt9vs",
    "neutral": "https://youtu.be/3FsrPEUt2Dg",
    "fear": "https://youtu.be/hx0Gzme1YJw",
    "disgust": "https://youtu.be/0pP4E6orF5c"
}

# Telugu Quotes
quotes = {
    "happy": "😊 సంతోషం అనేది మనసులోనే ఉంటుంది… దాన్ని పంచుకుంటే అది పెరుగుతుంది.",
    "sad": "💔 బాధలు వచ్చాయి అంటే అంతే… వెళ్తాయి కూడా. నువ్వు బలంగా ఉండు.",
    "angry": "🔥 కోపం వచ్చినప్పుడు నిశ్శబ్దం ఉత్తమ ఆయుధం.",
    "neutral": "🌿 ఇవాళ ఎలా ఉన్నా… రేపు ఇంకా మంచిదే!",
    "surprise": "🤩 జీవితం ఇచ్చే చిన్న చిన్న ఆశ్చర్యాలు కూడా పెద్ద ఆనందాలు!",
    "fear": "💪 భయం మనసులోనే ఉంటుంది… దాన్ని జయిస్తే నువ్వే గెలిచినవాడు.",
    "disgust": "😒 నీ విలువ నీకు తెలుసు… నిన్ను అర్థం చేసుకోని వాళ్ల కోసం బాధపడకు."
}

# UI Selection
st.subheader("Choose Input Method")
source = st.radio("Select:", ["Upload Photo", "Take Selfie (Laptop Camera)"])

image_to_process = None

# Upload Image
if source == "Upload Photo":
    uploaded_file = st.file_uploader("Upload your selfie", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image_to_process = Image.open(uploaded_file)
        st.image(image_to_process, width=300)

# Laptop Camera Capture
elif source == "Take Selfie (Laptop Camera)":
    st.info("Click to capture from your laptop camera.")
    cam = cv2.VideoCapture(0)

    if cam.isOpened():
        ret, frame = cam.read()
        cam.release()

        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_to_process = Image.fromarray(frame)
            st.image(image_to_process, width=300)
        else:
            st.error("Could not capture image!")
    else:
        st.error("Camera not accessible!")

# Emotion Detection
if image_to_process is not None:
    with st.spinner("Detecting your emotion… please wait…"):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            image_to_process.save(tmp.name)
            img_path = tmp.name

        result = DeepFace.analyze(img_path, actions=["emotion"], enforce_detection=False)

        if isinstance(result, list):
            result = result[0]

        mood = result.get("dominant_emotion", "neutral")

    st.success(f"🎭 Detected Mood: *{mood.upper()}*")

    st.write("### 🎵 Telugu Song Recommendation")
    st.write(music_map[mood])

    st.write("### 💬 Telugu Quote for You")
    st.write(quotes[mood])