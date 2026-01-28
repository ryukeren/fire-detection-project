import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import time
import pandas as pd
import matplotlib.pyplot as plt

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="🔥 Fire Detection System",
    page_icon="🔥",
    layout="wide"
)

# ------------------ LOAD MODEL ------------------
@st.cache_resource
def load_model():
    return YOLO("model/fire_model.pt")

model = load_model()

# ------------------ SESSION STATE ------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------ FUNCTIONS ------------------
def get_severity(conf):
    if conf < 0.5:
        return "Low 🔹"
    elif conf < 0.75:
        return "Medium 🟠"
    else:
        return "High 🔴"

def log_detection(class_name, conf):
    st.session_state.history.append({
        "Time": time.strftime("%H:%M:%S"),
        "Class": class_name,
        "Confidence": float(conf),
        "Severity": get_severity(conf)
    })

# ------------------ SIDEBAR ------------------
st.sidebar.title("🔥 Fire Detection System")

mode = st.sidebar.radio(
    "Select Mode",
    ["📷 Image", "🎥 Video File", "📸 Webcam"]
)

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    0.1, 0.9, 0.5, 0.05
)

st.sidebar.markdown("---")
st.sidebar.info("""
Modes:
• Image: Upload image  
• Video: Upload video file  
• Webcam: Live camera  
""")

# ------------------ HEADER ------------------
st.markdown("## 🔥 Fire Detection Using YOLOv8")
st.markdown("### Smart AI System for Fire & Smoke Detection")

# ------------------ IMAGE MODE ------------------
if mode == "📷 Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image_pil = Image.open(uploaded_file).convert("RGB")
        image = np.array(image_pil)

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Input Image", use_container_width=True)

        results = model(image, conf=conf_threshold)
        result = results[0]
        annotated = result.plot()

        with col2:
            st.image(annotated, caption="Detection Result", use_container_width=True)

        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            st.success("🔥 Fire/Smoke Detected!")

            for box, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
                class_name = model.names[int(cls)]
                severity = get_severity(float(conf))

                st.write(f"**{class_name.upper()}** | Confidence: {float(conf):.2f} | Severity: {severity}")
                log_detection(class_name, conf)
        else:
            st.warning("No fire detected.")

# ------------------ VIDEO MODE ------------------
elif mode == "🎥 Video File":
    video_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

    if video_file:
        tfile = open("temp_video.mp4", "wb")
        tfile.write(video_file.read())

        cap = cv2.VideoCapture("temp_video.mp4")
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=conf_threshold)
            annotated = results[0].plot()

            stframe.image(annotated, channels="BGR", use_container_width=True)

        cap.release()

# ------------------ WEBCAM MODE ------------------
elif mode == "📸 Webcam":
    run = st.checkbox("Start Webcam")

    if run:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=conf_threshold)
            result = results[0]
            annotated = result.plot()

            stframe.image(annotated, channels="BGR", use_container_width=True)

            boxes = result.boxes
            if boxes is not None:
                for cls, conf in zip(boxes.cls, boxes.conf):
                    class_name = model.names[int(cls)]
                    log_detection(class_name, conf)

        cap.release()

# ------------------ HISTORY PANEL ------------------
st.markdown("---")
st.markdown("## 📊 Detection History")

if len(st.session_state.history) > 0:
    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True)

    # ------------------ CONFIDENCE GRAPH ------------------
    st.markdown("## 📈 Confidence Graph")

    fig, ax = plt.subplots()
    ax.plot(df["Confidence"], marker="o")
    ax.set_title("Detection Confidence Over Time")
    ax.set_xlabel("Detection Index")
    ax.set_ylabel("Confidence")
    st.pyplot(fig)


else:
    st.info("No detections yet.")

# ------------------ FOOTER ------------------
st.markdown("---")
st.markdown(
    "<center>🚀 Fire Detection System using YOLOv8 |</center>",
    unsafe_allow_html=True
)

