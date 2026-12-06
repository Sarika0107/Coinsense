"""
CoinSense 2.0 - Streamlit frontend.

Tab 1 "Count & Ask":  photo -> coin boxes, total, status, count table (Project 1)
                      + "Ask CoinSense" box: type a question, get an answer (Project 2)
Tab 2 "Before / After": two photos -> what was added or removed (Project 2, Rule 2)

Run on the Jetson (inside the yolo_gpu environment):
    export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
    streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.fileWatcherType none
Then open http://192.168.55.1:8501 in the laptop's browser.
"""

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from backend import config
from backend.detector import CoinDetector
from backend.pipeline import CoinPipeline
from backend.assistant import ask, ollama_available, money, describe_coins
from backend.compare import compare

st.set_page_config(page_title="CoinSense 2.0", page_icon="🪙", layout="wide")

STATUS_STYLE = {
    "green": ("#1e7b34", "#e6f4ea"),
    "yellow": ("#8a6100", "#fff4ce"),
    "red": ("#a3201b", "#fde7e6"),
    "grey": ("#555555", "#eeeeee"),
}
SAMPLES = Path("data/samples")
EXAMPLE_QUESTIONS = [
    "Do I have enough for laundry? It's $3",
    "Is this enough for a 50 cent gum?",
    "I need 2 dollars for the bus",
    "How much money is here?",
]


# ------------------------------------------------------------------ helpers

@st.cache_resource(show_spinner="Loading the coin model...")
def load_detector(model_path):
    """Load the YOLO model once and keep it in memory."""
    return CoinDetector(model_path)


@st.cache_data(ttl=30, show_spinner=False)
def llm_ready():
    """Is Ollama running with llama3.2:1b? (checked at most every 30 s)"""
    return ollama_available()


def decode_image(data):
    """Bytes of a jpg/png -> OpenCV BGR image."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def grab_jetson_frame(camera_index):
    """Take one frame from the USB webcam plugged into the Jetson."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return None
    for _ in range(5):              # first frames are often dark, skip them
        cap.read()
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def banner(text, color):
    text_color, bg_color = STATUS_STYLE.get(color, STATUS_STYLE["grey"])
    st.markdown(
        f"""<div style="background:{bg_color};color:{text_color};padding:14px 18px;
        border-radius:10px;border-left:8px solid {text_color};font-size:1.15rem;
        font-weight:600;margin-bottom:8px;">{text}</div>""",
        unsafe_allow_html=True,
    )


def run(pipeline, frame):
    """Run the backend on one image and time it."""
    start = time.time()
    annotated, detections, decision = pipeline.process_frame(frame, use_stabilizer=False)
    return annotated, detections, decision, (time.time() - start) * 1000


def fit_height(img, height=520):
    """Resize for display so tall phone photos do not fill the whole page."""
    h, w = img.shape[:2]
    if h <= height:
        return img
    return cv2.resize(img, (int(w * height / h), height), interpolation=cv2.INTER_AREA)


def show_bgr(img, caption, stretch=False):
    rgb = cv2.cvtColor(fit_height(img), cv2.COLOR_BGR2RGB)
    st.image(rgb, caption=caption, width="stretch" if stretch else "content")


def count_table(counts):
    return pd.DataFrame({
        "Coin": [c.capitalize() for c in counts],
        "Count": [counts[c] for c in counts],
        "Value": [money(counts[c] * config.COIN_VALUES[c]) for c in counts],
    })


# ------------------------------------------------------------------ sidebar

st.sidebar.title("⚙️ Settings")

source = st.sidebar.radio(
    "Input (Count & Ask tab)",
    ["Upload a photo", "Sample photo", "Laptop camera", "Jetson USB webcam"],
    help="Where the coin image comes from.",
)

use_target = st.sidebar.checkbox("Show a target amount", value=False,
                                 help="Project 1 Rule 1. In 2.0 you can also just ask a question.")
target_dollars = st.sidebar.number_input(
    "Target amount ($)", min_value=0.01, max_value=500.0, value=2.50, step=0.25,
    format="%.2f", disabled=not use_target,
)
target_cents = round(target_dollars * 100) if use_target else None

min_conf = st.sidebar.slider(
    "Minimum confidence", 0.10, 0.90, float(config.MIN_CONFIDENCE), 0.05,
    help="Detections below this are ignored.",
)
sure_conf = st.sidebar.slider(
    "'Sure' confidence", min_conf, 0.95, max(min_conf, float(config.SURE_CONFIDENCE)), 0.05,
    help="Coins between the two sliders are marked as unsure (grey box) -> Rule 3.",
)

st.sidebar.divider()
st.sidebar.subheader("💬 Language model")
ready = llm_ready()
use_llm = st.sidebar.toggle("Let Llama 3.2 word the answers", value=ready, disabled=not ready)
if ready:
    st.sidebar.success("Ollama + llama3.2:1b running")
else:
    st.sidebar.warning("Ollama not found – answers use the fixed template "
                       "(start it with `docker start ollama`).")

st.sidebar.divider()
model_path = st.sidebar.text_input("Model file", config.DEFAULT_MODEL_PATH)
camera_index = st.sidebar.number_input("Jetson camera index", 0, 5, 0, 1,
                                       disabled=source != "Jetson USB webcam")

# ------------------------------------------------------------------ header

st.title("🪙 CoinSense 2.0 – Ask CoinSense")
st.caption("Fine-tuned YOLOv8n on an NVIDIA Jetson counts pennies, nickels, dimes and quarters. "
           "Ask a question in plain English, or compare two photos to see what changed.")

for key, default in [("history", []), ("chat", []), ("photo_id", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

try:
    detector = load_detector(model_path)
except FileNotFoundError as err:
    st.error(f"{err}")
    st.stop()

detector.min_confidence = min_conf
config.SURE_CONFIDENCE = sure_conf          # used by Detection.is_sure
pipeline = CoinPipeline(detector, target_cents=target_cents)

tab_ask, tab_compare = st.tabs(["🪙 Count & Ask", "🔁 Before / After"])

# ================================================================== TAB 1: Count & Ask

with tab_ask:
    frame, photo_id = None, None

    if source == "Upload a photo":
        file = st.file_uploader("Upload a photo of coins on a table", type=["jpg", "jpeg", "png"])
        if file is not None:
            frame, photo_id = decode_image(file.getvalue()), file.file_id

    elif source == "Sample photo":
        samples = sorted(SAMPLES.glob("*.jpg")) if SAMPLES.exists() else []
        if samples:
            pick = st.selectbox("Sample photo", samples, format_func=lambda p: p.name)
            frame, photo_id = cv2.imread(str(pick)), str(pick)
        else:
            st.warning("No sample photos found in data/samples/.")

    elif source == "Laptop camera":
        shot = st.camera_input("Point the camera down at the coins and take a photo")
        if shot is not None:
            frame, photo_id = decode_image(shot.getvalue()), shot.file_id

    else:
        st.write("Place the coins under the Jetson webcam, then press the button.")
        if st.button("📸 Capture from Jetson webcam", type="primary"):
            grabbed = grab_jetson_frame(int(camera_index))
            if grabbed is None:
                st.error("No camera signal – check the webcam is plugged into the Jetson.")
            else:
                st.session_state.last_frame = grabbed
                st.session_state.last_frame_id = datetime.now().isoformat()
        if "last_frame" in st.session_state:
            frame = st.session_state.last_frame
            photo_id = st.session_state.last_frame_id

    if frame is None:
        st.info("👈 Choose an input on the left and add a photo of coins to start.")
    else:
        # a new photo starts a new conversation
        if photo_id != st.session_state.photo_id:
            st.session_state.photo_id = photo_id
            st.session_state.chat = []

        annotated, detections, decision, elapsed_ms = run(pipeline, frame)

        left, right = st.columns([3, 2])
        with left:
            show_bgr(annotated, f"Detections (processed in {elapsed_ms:.0f} ms)")

        with right:
            st.metric("Total", money(decision.total_cents),
                      delta=None if target_cents is None
                      else f"{(decision.total_cents - target_cents) / 100:+.2f} vs target")
            banner(decision.message, decision.color)
            st.dataframe(count_table(decision.counts), hide_index=True, width="stretch")
            c1, c2, c3 = st.columns(3)
            c1.metric("Coins", len(detections))
            c2.metric("Unsure", decision.unsure_count)
            c3.metric("Overlaps", decision.overlapping_pairs)
            for roll in decision.roll_ready:
                st.success(f"🎉 {roll}")

        # ---------------------------------------------------- Ask CoinSense
        st.divider()
        st.subheader("💬 Ask CoinSense")
        st.caption("Ask about the coins in this photo, e.g. *\"Do I have enough for laundry? It's $3\"*.")

        ex_cols = st.columns(len(EXAMPLE_QUESTIONS))
        clicked = None
        for col, q in zip(ex_cols, EXAMPLE_QUESTIONS):
            if col.button(q, width="stretch"):
                clicked = q

        with st.form("ask_form", clear_on_submit=True):
            typed = st.text_input("Your question", placeholder="Type a question about your coins…")
            sent = st.form_submit_button("Ask", type="primary")

        question = clicked or (typed.strip() if sent and typed.strip() else None)
        if question:
            with st.spinner("CoinSense is thinking…"):
                answer = ask(question, decision, use_llm=use_llm)
            st.session_state.chat.append(answer)

        if st.session_state.chat:
            for a in reversed(st.session_state.chat):          # newest first
                with st.chat_message("user"):
                    st.write(a.question)
                with st.chat_message("assistant", avatar="🪙"):
                    banner(a.answer, a.color)
                    details = [f"status **{a.status}**"]
                    if a.amount_cents is not None:
                        details.append(f"amount found: **{money(a.amount_cents)}** ({a.amount_method})")
                    if a.coins_to_add:
                        details.append(f"add: **{describe_coins(a.coins_to_add)}**")
                    details.append(("worded by Llama 3.2" if a.answer_source == "llm"
                                    else "template answer") + f" · {a.seconds:.1f} s")
                    st.caption(" · ".join(details))
            if st.button("🗑️ Clear conversation"):
                st.session_state.chat = []
                st.rerun()
        else:
            st.caption("No questions yet.")

        # ---------------------------------------------------- history (Project 1)
        st.divider()
        h1, h2 = st.columns([3, 1])
        with h1:
            st.subheader("Count history")
        with h2:
            if st.button("💾 Save this count"):
                counts = decision.counts
                st.session_state.history.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Total": money(decision.total_cents),
                    "Pennies": counts["penny"], "Nickels": counts["nickel"],
                    "Dimes": counts["dime"], "Quarters": counts["quarter"],
                    "Status": decision.status,
                })
        if st.session_state.history:
            hist = pd.DataFrame(st.session_state.history)
            st.dataframe(hist, hide_index=True, width="stretch")
            st.download_button("⬇️ Download history (CSV)", hist.to_csv(index=False),
                               "coinsense_history.csv", "text/csv")
        else:
            st.caption("No saved counts yet. Press **Save this count** to keep a result.")

        with st.expander("Raw backend output (JSON)"):
            st.json({"detector": decision.to_dict(),
                     "last_answer": st.session_state.chat[-1].to_dict() if st.session_state.chat else None})

# ================================================================== TAB 2: Before / After

with tab_compare:
    st.write("Take a photo of the coins, add or remove some, then take another photo from the same spot.")

    use_samples = st.checkbox("Use the two sample photos", value=False)
    images = {}
    if use_samples:
        for name, path in (("before", SAMPLES / "coins_1.jpg"), ("after", SAMPLES / "coins_2.jpg")):
            img = cv2.imread(str(path))
            if img is not None:
                images[name] = img
    else:
        u1, u2 = st.columns(2)
        before_file = u1.file_uploader("📷 Before", type=["jpg", "jpeg", "png"], key="before")
        after_file = u2.file_uploader("📷 After", type=["jpg", "jpeg", "png"], key="after")
        if before_file is not None:
            images["before"] = decode_image(before_file.getvalue())
        if after_file is not None:
            images["after"] = decode_image(after_file.getvalue())

    if len(images) < 2:
        st.info("Add a **Before** and an **After** photo to compare them.")
    else:
        ann_b, _, dec_b, _ = run(pipeline, images["before"])
        ann_a, _, dec_a, _ = run(pipeline, images["after"])
        change = compare(dec_b, dec_a)

        banner(change.message, change.color)

        p1, p2 = st.columns(2)
        with p1:
            show_bgr(ann_b, f"Before – {money(dec_b.total_cents)}")
        with p2:
            show_bgr(ann_a, f"After – {money(dec_a.total_cents)}")

        m1, m2, m3 = st.columns(3)
        m1.metric("Before", money(dec_b.total_cents))
        m2.metric("After", money(dec_a.total_cents))
        m3.metric("Change", change.to_dict()["change_total"])

        st.dataframe(pd.DataFrame(change.table()), hide_index=True, width="stretch")

        with st.expander("Raw backend output (JSON)"):
            st.json(change.to_dict())
