import os

os.environ.pop("TF_USE_LEGACY_KERAS", None)

import streamlit as st
import cv2
import numpy as np
import tempfile
import time
from pathlib import Path
from PIL import Image
from keras.models import load_model

st.set_page_config(
    page_title="Drowsiness Detection System",
    page_icon="🚘",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "drowsiness_model.keras"
FACE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

@st.cache_resource
def load_resources():
    model = load_model(str(MODEL_PATH), compile=False)
    face_detector = cv2.CascadeClassifier(FACE_PATH)
    return model, face_detector

try:
    model, face_detector = load_resources()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

st.title("🚘 Driver Drowsiness Detection System")
st.write("Detect drowsiness using a trained CNN, OpenCV and DeepFace.")

st.sidebar.header("Detection Settings")
mode = st.sidebar.radio(
    "Select Detection Mode",
    ["Image Upload", "Real-Time Webcam", "Video Upload"]
)

age_enabled = st.sidebar.checkbox("Enable Age Estimation", value=False)
threshold = st.sidebar.slider(
    "Drowsiness threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)

def estimate_age(face):
    try:
        from deepface import DeepFace
        result = DeepFace.analyze(
            img_path=face,
            actions=["age"],
            detector_backend="skip",
            enforce_detection=False
        )
        if isinstance(result, list):
            result = result[0]
        return str(int(result["age"]))
    except Exception:
        return "N/A"

def detect_drowsiness(frame):
    output = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    drowsy_count = 0
    alert_count = 0

    for x, y, w, h in faces:
        face = frame[y:y+h, x:x+w]

        if face.size == 0:
            continue

        resized = cv2.resize(face, (64, 64))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        data = rgb.astype("float32") / 255.0
        data = np.expand_dims(data, axis=0)

        probability = float(
            model.predict(data, verbose=0)[0][0]
        )

        if probability < threshold:
            label = "DROWSY"
            color = (0, 0, 255)
            confidence = 1 - probability
            drowsy_count += 1
        else:
            label = "NON-DROWSY"
            color = (0, 255, 0)
            confidence = probability
            alert_count += 1

        cv2.rectangle(
            output, (x, y), (x+w, y+h), color, 2
        )

        text = f"{label} {confidence*100:.1f}%"

        if age_enabled:
            age = estimate_age(face)
            text += f" Age: {age}"

        cv2.putText(
            output,
            text,
            (x, max(y-10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    if drowsy_count > 0:
        cv2.rectangle(
            output, (0, 0),
            (output.shape[1], 38), (0, 0, 255), -1
        )
        cv2.putText(
            output,
            "WARNING: DROWSINESS DETECTED!",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

    return output, drowsy_count, alert_count

if mode == "Image Upload":
    st.subheader("Upload an Image")

    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        frame = cv2.cvtColor(
            np.array(image), cv2.COLOR_RGB2BGR
        )

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Original Image")

        with st.spinner("Detecting faces and drowsiness..."):
            result, drowsy, alert = detect_drowsiness(frame)

        with col2:
            st.image(
                cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                caption="Detection Result"
            )

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Faces", drowsy + alert)
        c2.metric("Drowsy", drowsy)
        c3.metric("Non-Drowsy", alert)

        if drowsy > 0:
            st.error("Warning! Drowsiness detected.")
        elif alert > 0:
            st.success("No drowsiness detected.")
        else:
            st.warning("No face detected.")

elif mode == "Real-Time Webcam":
    st.subheader("Live Webcam Detection")
    st.info(
        "Click Start Webcam. Press Q or Esc in the webcam "
        "window to stop."
    )

    if st.button("Start Webcam"):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Cannot open webcam.")
        else:
            last_popup = 0

            try:
                while cap.isOpened():
                    ret, frame = cap.read()

                    if not ret:
                        break

                    result, drowsy, alert = detect_drowsiness(frame)

                    if drowsy > 0:
                        cv2.putText(
                            result,
                            "ALERT! PLEASE WAKE UP",
                            (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2
                        )

                        if time.time() - last_popup > 10:
                            try:
                                import winsound
                                winsound.Beep(1500, 300)
                            except Exception:
                                pass
                            last_popup = time.time()

                    cv2.imshow("Live Drowsiness Detection", result)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

            finally:
                cap.release()
                cv2.destroyAllWindows()

            st.success("Webcam stopped.")

elif mode == "Video Upload":
    st.subheader("Upload a Video")

    uploaded_video = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:
        st.video(uploaded_video)

        if st.button("Analyze Video"):
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".mp4"
            ) as temp:
                temp.write(uploaded_video.getbuffer())
                input_path = temp.name

            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():
                st.error("Unable to open video.")
                os.unlink(input_path)
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 25

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            fd, output_path = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)

            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            if not writer.isOpened():
                cap.release()
                os.unlink(input_path)
                os.unlink(output_path)
                st.error("Unable to create output video.")
                st.stop()

            progress = st.progress(0)
            preview = st.empty()
            frame_number = 0
            drowsy_frames = 0

            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    result, drowsy, alert = detect_drowsiness(frame)
                    writer.write(result)

                    frame_number += 1
                    if drowsy > 0:
                        drowsy_frames += 1

                    if frame_number % 10 == 0:
                        preview.image(
                            cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                        )

                    if total > 0:
                        progress.progress(
                            min(frame_number / total, 1.0)
                        )

            finally:
                cap.release()
                writer.release()

            progress.progress(1.0)
            st.success("Video analysis completed.")
            st.write(f"Frames containing drowsiness: {drowsy_frames}")

            with open(output_path, "rb") as f:
                video_bytes = f.read()

            st.download_button(
                "Download Analyzed Video",
                data=video_bytes,
                file_name="drowsiness_result.mp4",
                mime="video/mp4"
            )

            os.unlink(input_path)
            os.unlink(output_path)