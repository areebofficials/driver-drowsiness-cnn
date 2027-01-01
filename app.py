import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from streamlit_webrtc import webrtc_streamer, import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration
import av
import time
import os
import urllib.request

# ==========================================
# PAGE CONFIG & STYLING
# ==========================================
st.set_page_config(page_title="Driver Drowsiness AI", page_icon="🚗", layout="centered")

st.markdown("""
    <style>
    .main {background-color: #0e1117; color: white;}
    .stAlert {border-radius: 10px;}
    </style>
""", unsafe_allow_html=True)

st.title("🚗 Driver Drowsiness Detection System")
st.write("Real-time CNN model that monitors eye state and triggers an alarm if drowsiness is detected.")

# ==========================================
# LOAD MODEL & HAAR CASCADES
# ==========================================
def get_cascade_path(filename):
    cv2_dir = os.path.dirname(cv2.__file__)
    candidate_1 = os.path.join(cv2_dir, "data", filename)
    if os.path.exists(candidate_1):
        return candidate_1

    if not os.path.exists(filename):
        gh_host = "raw.githubusercontent." + "com"
        base_url = f"https://{gh_host}/opencv/opencv/master/data/haarcascades/"
        urllib.request.urlretrieve(base_url + filename, filename)
    return filename

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("drowsiness_cnn_model.keras")
    face_path = get_cascade_path("haarcascade_frontalface_default.xml")
    eye_path = get_cascade_path("haarcascade_eye.xml")

    face_cascade = cv2.CascadeClassifier(face_path)
    eye_cascade = cv2.CascadeClassifier(eye_path)
    return model, face_cascade, eye_cascade

try:
    model, face_cascade, eye_cascade = load_assets()
except Exception as e:
    st.error(f"❌ Model ya Cascade load nahi ho saka: {e}")
    st.stop()

# ==========================================
# SIDEBAR CONTROLS (CALIBRATION)
# ==========================================
st.sidebar.header("⚙️ Calibration & Settings")
flip_labels = st.sidebar.checkbox("🔄 Flip Class Labels (Agar Open ko Closed dikhaye)", value=False)
confidence_threshold = st.sidebar.slider("Detection Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
closed_frame_limit = st.sidebar.slider("Live Stream Closed Frames Limit", min_value=3, max_value=25, value=8)

def is_eye_closed(pred_score):
    if flip_labels:
        return pred_score > confidence_threshold
    return pred_score < confidence_threshold

def play_alarm_sound():
    alarm_js = """
    <script>
    var ctx = new (window.AudioContext || window.webkitAudioContext)();
    var osc = ctx.createOscillator();
    var gain = ctx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    gain.gain.setValueAtTime(0.6, ctx.currentTime);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.7);
    </script>
    """
    st.components.v1.html(alarm_js, height=0)

if st.sidebar.button("🔊 Test Alarm Sound"):
    play_alarm_sound()
    st.sidebar.success("Alarm beep triggered!")

# ==========================================
# MODE SELECTION
# ==========================================
mode = st.radio(
    "Select Demo Mode:",
    ["📸 Instant Camera Check (Recommended)", "🎥 Live WebRTC Stream"],
    horizontal=True
)

if mode == "📸 Instant Camera Check (Recommended)":
    st.info("👇 Photo lein. Agar aankhein khuli hone par bhi 'Closed' dikhaye to left sidebar mein **'🔄 Flip Class Labels'** ko tick kar dein!")
    cam_img = st.camera_input("Capture Driver Face")
    
    if cam_img is not None:
        file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        if len(faces) == 0:
            st.warning("⚠️ Chehra detect nahi hua, thodi roshni mein camera ke kareeb aayein.")
        else:
            drowsy_flag = False
            raw_scores = []
            
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 200, 0), 3)
                roi_gray = gray[y:y+int(h*0.55), x:x+w]
                roi_color = img[y:y+int(h*0.55), x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray, 1.08, 3, minSize=(20, 20))

                if len(eyes) > 0:
                    eye_boxes = eyes[:2]
                else:
                    eh_est = int(h * 0.25)
                    ey_est = int(h * 0.22)
                    eye_boxes = [
                        (int(w * 0.15), ey_est, int(w * 0.30), eh_est),
                        (int(w * 0.55), ey_est, int(w * 0.30), eh_est)
                    ]

                for (ex, ey, ew, eh) in eye_boxes:
                    eye_crop = roi_color[ey:ey+eh, ex:ex+ew]
                    if eye_crop.size == 0:
                        continue
                    eye_img = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB)
                    eye_input = np.expand_dims(cv2.resize(eye_img, (64, 64)) / 255.0, axis=0)
                    pred = float(model.predict(eye_input, verbose=0)[0][0])
                    raw_scores.append(pred)
                    
                    if is_eye_closed(pred):
                        drowsy_flag = True
                        color = (0, 0, 255)
                        label = f"Closed ({pred:.2f})"
                    else:
                        color = (0, 255, 0)
                        label = f"Open ({pred:.2f})"
                        
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                    cv2.putText(roi_color, label, (ex, max(15, ey-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="AI Detection Result", use_container_width=True)
            
            if raw_scores:
                st.caption(f"🔍 Raw CNN Eye Score(s): {[round(s, 3) for s in raw_scores]} (Threshold: {confidence_threshold})")
            
            if drowsy_flag:
                st.error("🚨 **WAKE UP! DROWSINESS DETECTED (Eyes Closed)!** 🚨")
                play_alarm_sound()
            else:
                st.success("✅ **Driver is Awake & Attentive (Eyes Open)**")

else:
    st.info("👇 **START** dabayein (Localhost par best chalta hai).")

    class DrowsinessProcessor(VideoTransformerBase):
        def __init__(self):
            self.closed_frames = 0
            self.is_drowsy = False

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

            closed_eyes = 0
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 200, 0), 2)
                roi_gray = gray[y:y+int(h*0.55), x:x+w]
                roi_color = img[y:y+int(h*0.55), x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.08, minNeighbors=3, minSize=(20, 20))
                
                eye_boxes = eyes[:2] if len(eyes) > 0 else [
                    (int(w * 0.15), int(h * 0.22), int(w * 0.30), int(h * 0.25)),
                    (int(w * 0.55), int(h * 0.22), int(w * 0.30), int(h * 0.25))
                ]

                for (ex, ey, ew, eh) in eye_boxes:
                    eye_crop = roi_color[ey:ey+eh, ex:ex+ew]
                    if eye_crop.size == 0:
                        continue
                    eye_rgb = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB)
                    eye_resized = cv2.resize(eye_rgb, (64, 64)) / 255.0
                    eye_input = np.expand_dims(eye_resized, axis=0)
                    pred = float(model.predict(eye_input, verbose=0)[0][0])

                    if is_eye_closed(pred):
                        closed_eyes += 1
                        label = f"Closed ({pred:.2f})"
                        color = (0, 0, 255)
                    else:
                        label = f"Open ({pred:.2f})"
                        color = (0, 255, 0)

                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                    cv2.putText(roi_color, label, (ex, max(15, ey-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            if len(faces) > 0 and closed_eyes >= 1:
                self.closed_frames += 1
            else:
                self.closed_frames = max(0, self.closed_frames - 1)

            if self.closed_frames >= closed_frame_limit:
                self.is_drowsy = True
                cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 0, 255), -1)
                cv2.putText(img, "WAKE UP! DROWSINESS ALERT!", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            else:
                self.is_drowsy = False
                cv2.putText(img, f"Status: AWAKE | Closed Frames: {self.closed_frames}/{closed_frame_limit}", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            return av.VideoFrame.from_ndarray(img, format="bgr24")

    s1 = "stun.l.google." + "com:19302"
    s2 = "stun1.l.google." + "com:19302"
    rtc_config = RTCConfiguration({"iceServers": [{"urls": [f"stun:{s1}", f"stun:{s2}"]}]})
    
    ctx = webrtc_streamer(
        key="drowsiness-stream",
        video_processor_factory=DrowsinessProcessor,
        rtc_configuration=rtc_config,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    status_placeholder = st.empty()
    if ctx.state.playing:
        while ctx.state.playing:
            if ctx.video_processor and ctx.video_processor.is_drowsy:
                status_placeholder.error("🚨 **DROWSINESS DETECTED! WAKE UP!** 🚨")
                play_alarm_sound()
            else:
VideoTransformerBase, RTCConfiguration
import av
import time
import os
import urllib.request

# ==========================================
# PAGE CONFIG & STYLING
# ==========================================
st.set_page_config(page_title="Driver Drowsiness AI", page_icon="🚗", layout="centered")

st.markdown("""
    <style>
    .main {background-color: #0e1117; color: white;}
    .stAlert {border-radius: 10px;}
    </style>
""", unsafe_allow_html=True)

st.title("🚗 Driver Drowsiness Detection System")
st.write("Real-time CNN model that monitors eye state and triggers an alarm if drowsiness is detected.")

# ==========================================
# LOAD MODEL & HAAR CASCADES
# ==========================================
def get_cascade_path(filename):
    cv2_dir = os.path.dirname(cv2.__file__)
    candidate_1 = os.path.join(cv2_dir, "data", filename)
    if os.path.exists(candidate_1):
        return candidate_1

    if not os.path.exists(filename):
        gh_host = "raw.githubusercontent." + "com"
        base_url = f"https://{gh_host}/opencv/opencv/master/data/haarcascades/"
        urllib.request.urlretrieve(base_url + filename, filename)
    return filename

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("drowsiness_cnn_model.keras")
    face_path = get_cascade_path("haarcascade_frontalface_default.xml")
    eye_path = get_cascade_path("haarcascade_eye.xml")

    face_cascade = cv2.CascadeClassifier(face_path)
    eye_cascade = cv2.CascadeClassifier(eye_path)
    return model, face_cascade, eye_cascade

try:
    model, face_cascade, eye_cascade = load_assets()
except Exception as e:
    st.error(f"❌ Model ya Cascade load nahi ho saka: {e}")
    st.stop()

# ==========================================
# SIDEBAR CONTROLS (CALIBRATION)
# ==========================================
st.sidebar.header("⚙️ Calibration & Settings")
flip_labels = st.sidebar.checkbox("🔄 Flip Class Labels (Agar Open ko Closed dikhaye)", value=False)
confidence_threshold = st.sidebar.slider("Detection Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
closed_frame_limit = st.sidebar.slider("Live Stream Closed Frames Limit", min_value=3, max_value=25, value=8)

def is_eye_closed(pred_score):
    # Default: 0 = Closed, 1 = Open -> pred < threshold means Closed
    # Agar flip_labels True ho: 1 = Closed, 0 = Open -> pred > threshold means Closed
    if flip_labels:
        return pred_score > confidence_threshold
    return pred_score < confidence_threshold

# Browser Alarm Sound Function
def play_alarm_sound():
    alarm_js = """
    <script>
    var ctx = new (window.AudioContext || window.webkitAudioContext)();
    var osc = ctx.createOscillator();
    var gain = ctx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    gain.gain.setValueAtTime(0.6, ctx.currentTime);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.7);
    </script>
    """
    st.components.v1.html(alarm_js, height=0)

if st.sidebar.button("🔊 Test Alarm Sound"):
    play_alarm_sound()
    st.sidebar.success("Alarm beep triggered!")

# ==========================================
# MODE SELECTION
# ==========================================
mode = st.radio(
    "Select Demo Mode:",
    ["📸 Instant Camera Check (Recommended)", "🎥 Live WebRTC Stream"],
    horizontal=True
)

if mode == "📸 Instant Camera Check (Recommended)":
    st.info("👇 Photo lein. Agar aankhein khuli hone par bhi 'Closed' dikhaye to left sidebar mein **'🔄 Flip Class Labels'** ko tick kar dein!")
    cam_img = st.camera_input("Capture Driver Face")
    
    if cam_img is not None:
        file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        if len(faces) == 0:
            st.warning("⚠️ Chehra detect nahi hua, thodi roshni mein camera ke kareeb aayein.")
        else:
            drowsy_flag = False
            raw_scores = []
            
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 200, 0), 3)
                roi_gray = gray[y:y+int(h*0.55), x:x+w]
                roi_color = img[y:y+int(h*0.55), x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray, 1.08, 3, minSize=(20, 20))

                # Agar Haar Cascade aankhein na pakad paye (jaise aankhein band hone par), to face ke eye-band se left/right eye crop karein
                eye_boxes = []
                if len(eyes) > 0:
                    eye_boxes = eyes[:2]
                else:
                    eh_est = int(h * 0.25)
                    ey_est = int(h * 0.22)
                    eye_boxes = [
                        (int(w * 0.15), ey_est, int(w * 0.30), eh_est),
                        (int(w * 0.55), ey_est, int(w * 0.30), eh_est)
                    ]

                for (ex, ey, ew, eh) in eye_boxes:
                    eye_crop = roi_color[ey:ey+eh, ex:ex+ew]
                    if eye_crop.size == 0:
                        continue
                    eye_img = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB)
                    eye_input = np.expand_dims(cv2.resize(eye_img, (64, 64)) / 255.0, axis=0)
                    pred = float(model.predict(eye_input, verbose=0)[0][0])
                    raw_scores.append(pred)
                    
                    if is_eye_closed(pred):
                        drowsy_flag = True
                        color = (0, 0, 255)
                        label = f"Closed ({pred:.2f})"
                    else:
                        color = (0, 255, 0)
                        label = f"Open ({pred:.2f})"
                        
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                    cv2.putText(roi_color, label, (ex, max(15, ey-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="AI Detection Result", use_container_width=True)
            
            if raw_scores:
                st.caption(f"🔍 Raw CNN Eye Score(s): {[round(s, 3) for s in raw_scores]} (Threshold: {confidence_threshold})")
            
            if drowsy_flag:
                st.error("🚨 **WAKE UP! DROWSINESS DETECTED (Eyes Closed)!** 🚨")
                play_alarm_sound()
            else:
                st.success("✅ **Driver is Awake & Attentive (Eyes Open)**")

else:
    st.info("👇 **START** dabayein (Localhost par best chalta hai).")

    class DrowsinessProcessor(VideoTransformerBase):
        def __init__(self):
            self.closed_frames = 0
            self.is_drowsy = False

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

            closed_eyes = 0
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 200, 0), 2)
                roi_gray = gray[y:y+int(h*0.55), x:x+w]
                roi_color = img[y:y+int(h*0.55), x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.08, minNeighbors=3, minSize=(20, 20))
                
                eye_boxes = eyes[:2] if len(eyes) > 0 else [
                    (int(w * 0.15), int(h * 0.22), int(w * 0.30), int(h * 0.25)),
                    (int(w * 0.55), int(h * 0.22), int(w * 0.30), int(h * 0.25))
                ]

                for (ex, ey, ew, eh) in eye_boxes:
                    eye_crop = roi_color[ey:ey+eh, ex:ex+ew]
                    if eye_crop.size == 0:
                        continue
                    eye_rgb = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB)
                    eye_resized = cv2.resize(eye_rgb, (64, 64)) / 255.0
                    eye_input = np.expand_dims(eye_resized, axis=0)
                    pred = float(model.predict(eye_input, verbose=0)[0][0])

                    if is_eye_closed(pred):
                        closed_eyes += 1
                        label = f"Closed ({pred:.2f})"
                        color = (0, 0, 255)
                    else:
                        label = f"Open ({pred:.2f})"
                        color = (0, 255, 0)

                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                    cv2.putText(roi_color, label, (ex, max(15, ey-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            if len(faces) > 0 and closed_eyes >= 1:
                self.closed_frames += 1
            else:
                self.closed_frames = max(0, self.closed_frames - 1)

            if self.closed_frames >= closed_frame_limit:
                self.is_drowsy = True
                cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 0, 255), -1)
                cv2.putText(img, "WAKE UP! DROWSINESS ALERT!", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            else:
                self.is_drowsy = False
                cv2.putText(img, f"Status: AWAKE | Closed Frames: {self.closed_frames}/{closed_frame_limit}", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            return av.VideoFrame.from_ndarray(img, format="bgr24")

    s1 = "stun.l.google." + "com:19302"
    s2 = "stun1.l.google." + "com:19302"
    rtc_config = RTCConfiguration({"iceServers": [{"urls": [f"stun:{s1}", f"stun:{s2}"]}]})
    
    ctx = webrtc_streamer(
        key="drowsiness-stream",
        video_processor_factory=DrowsinessProcessor,
        rtc_configuration=rtc_config,
