import os
import urllib.request
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Driver Drowsiness AI", page_icon="🚗", layout="centered"
)

st.title("🚗 Driver Drowsiness Detection System")
st.write(
    "Real-time CNN model that checks eye state and triggers an alarm if"
    " drowsiness is detected."
)


# Load Model & Haar Cascades
def get_cascade_path(filename):
  cv2_dir = os.path.dirname(cv2.__file__)
  candidate = os.path.join(cv2_dir, "data", filename)
  if os.path.exists(candidate):
    return candidate
  if not os.path.exists(filename):
    gh = "raw.githubusercontent." + "com"
    urllib.request.urlretrieve(
        f"https://{gh}/opencv/opencv/master/data/haarcascades/{filename}",
        filename,
    )
  return filename


@st.cache_resource
def load_assets():
  model = tf.keras.models.load_model("drowsiness_cnn_model.keras")
  face_cascade = cv2.CascadeClassifier(
      get_cascade_path("haarcascade_frontalface_default.xml")
  )
  eye_cascade = cv2.CascadeClassifier(get_cascade_path("haarcascade_eye.xml"))
  return model, face_cascade, eye_cascade


try:
  model, face_cascade, eye_cascade = load_assets()
except Exception as e:
  st.error(f"❌ Error loading model: {e}")
  st.stop()

# Sidebar Calibration
st.sidebar.header("⚙️ Calibration & Settings")
flip_labels = st.sidebar.checkbox(
    "🔄 Flip Class Labels (Agar Open ko Closed dikhaye)", value=False
)
threshold = st.sidebar.slider("Detection Threshold", 0.1, 0.9, 0.5, 0.05)


def is_eye_closed(score):
  return (score > threshold) if flip_labels else (score < threshold)


def play_alarm():
  st.components.v1.html(
      """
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
    """,
      height=0,
  )


if st.sidebar.button("🔊 Test Alarm Sound"):
  play_alarm()
  st.sidebar.success("Alarm played!")

# Camera Input
st.info(
    "👇 Camera se photo lein. Agar aankhein khuli hone par 'Closed' dikhaye to"
    " left sidebar mein **'🔄 Flip Class Labels'** tick kar dein."
)
cam_img = st.camera_input("Capture Driver Face")

if cam_img is not None:
  file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
  img = cv2.imdecode(file_bytes, 1)
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

  if len(faces) == 0:
    st.warning("⚠️ Chehra detect nahi hua, roshni mein camera ke kareeb aayein.")
  else:
    drowsy = False
    scores = []

    for x, y, w, h in faces:
      cv2.rectangle(img, (x, y), (x + w, y + h), (255, 200, 0), 3)
      roi_gray = gray[y : y + int(h * 0.55), x : x + w]
      roi_color = img[y : y + int(h * 0.55), x : x + w]
      eyes = eye_cascade.detectMultiScale(roi_gray, 1.08, 3, minSize=(20, 20))

      if len(eyes) > 0:
        eye_boxes = eyes[:2]
      else:
        eye_boxes = [
            (int(w * 0.15), int(h * 0.22), int(w * 0.30), int(h * 0.25)),
            (int(w * 0.55), int(h * 0.22), int(w * 0.30), int(h * 0.25)),
        ]

      for ex, ey, ew, eh in eye_boxes:
        crop = roi_color[ey : ey + eh, ex : ex + ew]
        if crop.size == 0:
          continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        inp = np.expand_dims(cv2.resize(rgb, (64, 64)) / 255.0, axis=0)
        pred = float(model.predict(inp, verbose=0)[0][0])
        scores.append(round(pred, 3))

        if is_eye_closed(pred):
          drowsy = True
          color = (0, 0, 255)
          label = f"Closed ({pred:.2f})"
        else:
          color = (0, 255, 0)
          label = f"Open ({pred:.2f})"

        cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), color, 2)
        cv2.putText(
            roi_color,
            label,
            (ex, max(15, ey - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    st.image(
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
        caption="AI Detection Result",
        use_container_width=True,
    )
    st.caption(f"🔍 Raw CNN Eye Scores: {scores} | Threshold: {threshold}")

    if drowsy:
      st.error("🚨 **WAKE UP! DROWSINESS DETECTED (Eyes Closed)!** 🚨")
      play_alarm()
    else:
      st.success("✅ **Driver is Awake & Attentive (Eyes Open)**")
