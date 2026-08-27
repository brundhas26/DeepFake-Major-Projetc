
import os
import tempfile
import time

import cv2
import librosa
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import streamlit as st
import torch
import torch.nn.functional as F

import fusion


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS — reference UI
# ============================================================

st.markdown("""
<style>
:root {
    --bg: #080d18;
    --panel: #111827;
    --panel2: #151d30;
    --border: #26334e;
    --blue: #6c63ff;
    --blue2: #4e46d9;
    --green: #25d89a;
    --red: #ff4655;
    --text: #edf2ff;
    --muted: #8995af;
}

.stApp {
    background:
        radial-gradient(circle at 80% 0%, rgba(67,80,180,.14), transparent 32%),
        linear-gradient(135deg, #070c17 0%, #0a1020 100%);
    color: var(--text);
}

.block-container {
    max-width: 1500px;
    padding: 26px 28px 40px;
}

section[data-testid="stSidebar"] {
    background: #111927;
    border-right: 1px solid #27334b;
}

section[data-testid="stSidebar"] > div {
    padding-top: 20px;
}

section[data-testid="stSidebar"] * {
    color: #dfe7fb;
}

[data-testid="stFileUploader"] {
    background: #10182a;
    border: 1px dashed #33415f;
    border-radius: 12px;
}

div.stButton > button {
    border-radius: 8px;
    border: 1px solid #4d5bd6;
    background: linear-gradient(135deg, #4d49cf, #6159e8);
    color: white;
    font-weight: 700;
    min-height: 42px;
}

div.stButton > button:hover {
    border-color: #8580ff;
    background: linear-gradient(135deg, #5a55e0, #7169f4);
}

.top-title {
    font-size: 30px;
    font-weight: 800;
    line-height: 1.1;
    margin-bottom: 4px;
}

.top-subtitle {
    color: #8f9ab4;
    font-size: 13px;
}

.sidebar-brand {
    padding: 4px 0 20px;
    border-bottom: 1px solid #29344a;
    margin-bottom: 20px;
}

.sidebar-brand .brand {
    font-size: 20px;
    font-weight: 800;
    color: #e7eaff;
}

.sidebar-brand .sub {
    color: #8995af;
    font-size: 11px;
    margin-top: 3px;
}

.side-heading {
    color: #9ab4e8;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
    margin: 17px 0 9px;
}

.nav-item {
    padding: 11px 12px;
    border-radius: 7px;
    margin-bottom: 7px;
    border: 1px solid transparent;
    color: #d8def1;
    font-size: 12px;
}

.nav-item.active {
    background: linear-gradient(90deg, #5653dd, #5f62dc);
    border-color: #7175ef;
    box-shadow: 0 5px 18px rgba(78,70,220,.2);
}

.nav-item.inactive {
    background: #0e1626;
    border-color: #202c43;
}

.status-card {
    background: #102a27;
    border: 1px solid #1b795e;
    border-radius: 8px;
    padding: 12px;
    margin-top: 15px;
}

.status-green {
    color: #36dca1;
    font-weight: 700;
    font-size: 11px;
}

.status-date {
    color: #8492aa;
    font-size: 9px;
    margin-top: 4px;
}

.pipeline {
    border-left: 1px solid #31405c;
    margin-left: 10px;
    padding-left: 15px;
}

.pipe-row {
    position: relative;
    padding: 5px 0 14px;
    font-size: 11px;
}

.pipe-dot {
    position: absolute;
    left: -22px;
    top: 5px;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: #24d398;
    color: #061a13;
    font-size: 10px;
    font-weight: 900;
    text-align: center;
    line-height: 16px;
}

.pipe-name {
    color: #d9e1f5;
    font-weight: 700;
}

.pipe-sub {
    color: #748198;
    margin-top: 2px;
}

.section-label {
    color: #769bf3;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .6px;
    margin: 18px 0 9px;
}

.result-card {
    background: linear-gradient(110deg, rgba(10,15,27,.98), rgba(13,18,31,.98));
    border: 1px solid #7c2634;
    border-radius: 10px;
    padding: 25px 28px;
    min-height: 170px;
}

.result-card.real {
    border-color: #20795e;
}

.final-small {
    color: #a4afc6;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

.final-title {
    color: #ff4b59;
    font-size: 29px;
    font-weight: 900;
    margin-top: 9px;
}

.final-title.real {
    color: #2bd79d;
}

.final-desc {
    color: #a2acc0;
    font-size: 11px;
    margin-top: 7px;
}

.risk-title {
    color: #a6b0c4;
    font-size: 10px;
    font-weight: 700;
}

.risk-score {
    font-size: 25px;
    font-weight: 900;
    margin-top: 5px;
}

.risk-label {
    color: #b1b9c9;
    font-size: 10px;
    margin-top: 2px;
}

.risk-track {
    height: 8px;
    border-radius: 8px;
    background: #20283d;
    margin-top: 12px;
    overflow: hidden;
}

.risk-fill {
    height: 100%;
    border-radius: 8px;
    background: #ff4556;
}

.risk-fill.real {
    background: #22d496;
}

.scale {
    display: flex;
    justify-content: space-between;
    color: #8490a7;
    font-size: 9px;
    margin-top: 5px;
}

.mini-card {
    background: #151c2e;
    border: 1px solid #222e47;
    border-radius: 7px;
    padding: 13px;
    min-height: 68px;
}

.mini-label {
    color: #8e9ab4;
    font-size: 9px;
}

.mini-value {
    color: #edf1ff;
    font-size: 18px;
    font-weight: 800;
    margin-top: 3px;
}

.panel {
    background: linear-gradient(145deg, #111a2a, #0e1625);
    border: 1px solid #25324a;
    border-radius: 8px;
    padding: 13px;
    margin-top: 12px;
}

.panel-title {
    color: #779cf4;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .5px;
    margin-bottom: 11px;
}

.model-card {
    background: #121b2d;
    border: 1px solid #293650;
    border-radius: 7px;
    padding: 13px;
    min-height: 145px;
}

.model-name {
    color: #cbd5ea;
    font-size: 11px;
    font-weight: 700;
}

.model-result {
    text-align: center;
    font-size: 18px;
    font-weight: 900;
    margin: 12px 0 4px;
}

.model-result.real {
    color: #2bd89d;
}

.model-result.fake {
    color: #ff4d5d;
}

.probability {
    color: #a7b1c4;
    font-size: 10px;
    text-align: center;
}

.bar {
    background: #30394d;
    height: 7px;
    border-radius: 7px;
    overflow: hidden;
    margin: 9px 0 7px;
}

.bar-fill-real {
    height: 100%;
    background: #28d399;
}

.bar-fill-fake {
    height: 100%;
    background: #ff4859;
}

.explain-note {
    background: #132a58;
    border: 1px solid #244b91;
    border-radius: 6px;
    padding: 8px 11px;
    color: #b9c8ea;
    font-size: 9px;
    margin-top: 9px;
}

.upload-card {
    background: #10182a;
    border: 1px solid #26334d;
    border-radius: 10px;
    padding: 18px;
}

.empty-state {
    border: 1px dashed #34425f;
    border-radius: 12px;
    background: #10182a;
    padding: 50px 25px;
    text-align: center;
    color: #8793aa;
}

.empty-title {
    color: #e7ecfb;
    font-size: 19px;
    font-weight: 800;
    margin-bottom: 7px;
}

.footer-note {
    color: #657189;
    font-size: 9px;
    padding-top: 14px;
}

div[data-testid="stMetric"] {
    background: transparent;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPERS
# ============================================================

def save_upload(upload):
    suffix = os.path.splitext(upload.name)[1] or ".tmp"
    f = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    f.write(upload.getbuffer())
    f.close()
    return f.name


def first_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return Image.fromarray(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )


def sample_frames(video_path, n=6):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, n, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(
                Image.fromarray(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )
            )

    cap.release()
    return frames


def gradcam(image):
    model = fusion.image_model
    model.eval()

    face = fusion.mtcnn(image)

    if face is None:
        return None, None

    face = face.float() / 255.0
    normalize = fusion.transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    face = normalize(face)
    x = face.unsqueeze(0).to(fusion.device)

    activations = []
    gradients = []

    def f_hook(module, inp, output):
        activations.append(output)

    def b_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    fh = model.layer4.register_forward_hook(f_hook)
    bh = model.layer4.register_full_backward_hook(b_hook)

    try:
        model.zero_grad()
        out = model(x)
        target = torch.argmax(out, dim=1)
        out[0, target].backward()

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1))[0]
        cam = cam.detach().cpu().numpy()

        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        cam = cv2.resize(cam, (224, 224))

        face_np = face.detach().cpu().permute(1, 2, 0).numpy()
        face_np = face_np - face_np.min()
        if face_np.max() > 0:
            face_np /= face_np.max()

        heat = cv2.applyColorMap(
            np.uint8(cam * 255),
            cv2.COLORMAP_JET,
        )
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255

        overlay = np.clip(
            0.55 * face_np + 0.45 * heat,
            0,
            1,
        )

        return face_np, heat, overlay

    finally:
        fh.remove()
        bh.remove()


def mfcc_figure(audio_path):
    audio, sr = librosa.load(
        audio_path,
        sr=fusion.SAMPLE_RATE,
        mono=True,
    )

    target = fusion.SAMPLE_RATE * fusion.AUDIO_DURATION

    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))
    else:
        audio = audio[:target]

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=fusion.N_MFCC,
        n_fft=fusion.N_FFT,
        hop_length=fusion.HOP_LENGTH,
    )

    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)

    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.imshow(mfcc, aspect="auto", origin="lower")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MFCC Coefficients")
    ax.set_title("MFCC Spectrogram", loc="left", fontsize=9)
    fig.tight_layout()
    return fig


def model_card(title, icon, result, fake):
    result_class = "fake" if result == "DEEPFAKE" else "real"
    real = 1.0 - fake

    st.markdown(
        f"""
        <div class="model-card">
            <div class="model-name">{icon} &nbsp;{title}</div>
            <div class="model-result {result_class}">{result}</div>
            <div class="probability">{fake*100:.2f}% Fake Probability</div>
            <div class="bar">
                <div class="bar-fill-{'fake' if result_class == 'fake' else 'real'}"
                     style="width:{fake*100:.2f}%"></div>
            </div>
            <div class="probability">{real*100:.2f}% Real Probability</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def decision_results(image_result, video_result, audio_result, audio_available):
    results = [image_result, video_result]
    if audio_available:
        results.append(audio_result)

    fake_votes = sum(x["prediction"] == "DEEPFAKE" for x in results)
    real_votes = sum(x["prediction"] == "REAL" for x in results)

    final = "DEEPFAKE" if fake_votes > real_votes else "REAL"
    agreement = max(fake_votes, real_votes)
    confidence = agreement / len(results)

    fake_average = float(np.mean([x["fake"] for x in results]))
    real_average = float(np.mean([x["real"] for x in results]))

    return final, confidence, fake_average, real_average, fake_votes, real_votes, agreement


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="brand">🛡️ DeepGuard AI</div>
        <div class="sub">Multimodal Deepfake Detection</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-heading">INPUT TYPE</div>', unsafe_allow_html=True)

    mode = st.radio(
        "Input",
        ["Image Analysis", "Video Analysis"],
        index=1,
        label_visibility="collapsed",
    )

    st.markdown('<div class="side-heading">ANALYSIS PIPELINE</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="pipeline">
        <div class="pipe-row">
            <div class="pipe-dot">✓</div>
            <div class="pipe-name">Video Processing</div>
            <div class="pipe-sub">Frames extracted</div>
        </div>
        <div class="pipe-row">
            <div class="pipe-dot">✓</div>
            <div class="pipe-name">Audio Extraction</div>
            <div class="pipe-sub">Audio extracted</div>
        </div>
        <div class="pipe-row">
            <div class="pipe-dot">✓</div>
            <div class="pipe-name">Image Analysis</div>
            <div class="pipe-sub">ResNet18</div>
        </div>
        <div class="pipe-row">
            <div class="pipe-dot">✓</div>
            <div class="pipe-name">Video Analysis</div>
            <div class="pipe-sub">CNN + LSTM</div>
        </div>
        <div class="pipe-row">
            <div class="pipe-dot">✓</div>
            <div class="pipe-name">Audio Analysis</div>
            <div class="pipe-sub">MFCC + CNN</div>
        </div>
        <div class="pipe-row">
            <div class="pipe-dot">✓</div>
            <div class="pipe-name">Fusion &amp; Decision</div>
            <div class="pipe-sub">Multimodal fusion</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if "analysis_done" in st.session_state and st.session_state.analysis_done:
        st.markdown("""
        <div class="status-card">
            <div class="status-green">✓ &nbsp; Analysis Completed</div>
            <div class="status-date">Current analysis result</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="footer-note">DeepGuard AI v2.0<br>Multimodal Deepfake Detection System</div>',
                unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

head_col, new_col = st.columns([5, 1])

with head_col:
    if "analysis_done" in st.session_state and st.session_state.analysis_done:
        st.markdown(
            '<div class="top-title">🟢 Analysis Completed</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="top-subtitle">Your media has been analyzed using multimodal AI models</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="top-title">🛡️ DeepGuard AI</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="top-subtitle">Multimodal deepfake detection for images and videos</div>',
            unsafe_allow_html=True,
        )

with new_col:
    st.write("")
    if st.button("↻  New Analysis", use_container_width=True):
        for key in [
            "analysis_done",
            "image_result",
            "video_result",
            "audio_result",
            "video_path",
            "image_path",
            "audio_path",
        ]:
            st.session_state.pop(key, None)
        st.rerun()


# ============================================================
# IMAGE MODE
# ============================================================

if mode == "Image Analysis":

    st.markdown('<div class="section-label">UPLOAD IMAGE</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.markdown("""
        <div class="empty-state">
            <div style="font-size:35px">🖼️</div>
            <div class="empty-title">Upload an image</div>
            <div>Choose a face image to analyze.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        path = save_upload(uploaded)
        image = Image.open(path).convert("RGB")

        st.image(image, use_container_width=True)

        if st.button("🔍 Analyze Image", use_container_width=True):
            with st.spinner("Analyzing image..."):
                result = fusion.predict_image(path)

            st.session_state.analysis_done = True
            st.session_state.image_result = result
            st.session_state.image_path = path
            st.rerun()

    if st.session_state.get("analysis_done") and "image_result" in st.session_state:
        result = st.session_state.image_result
        fake = result["fake"]
        final = result["prediction"]
        confidence = max(result["fake"], result["real"])

        st.markdown('<div class="section-label">FINAL RESULT</div>', unsafe_allow_html=True)

        rc = "real" if final == "REAL" else ""
        title = "REAL IMAGE" if final == "REAL" else "DEEPFAKE DETECTED"
        desc = (
            "The image appears to be authentic based on the visual analysis."
            if final == "REAL"
            else
            "The image is likely AI-generated or manipulated."
        )

        st.markdown(f"""
        <div class="result-card {rc}">
            <div class="final-small">FINAL RESULT</div>
            <div class="final-title {rc}">{'🟢' if final == 'REAL' else '🔴'} {title}</div>
            <div class="final-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f'<div class="mini-card"><div class="mini-label">AI Confidence</div><div class="mini-value">{confidence*100:.1f}%</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="mini-card"><div class="mini-label">Deepfake Probability</div><div class="mini-value">{fake*100:.1f}%</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="panel"><div class="panel-title">EXPLAINABLE AI - VISUAL (GRAD-CAM)</div>',
                    unsafe_allow_html=True)

        try:
            img = Image.open(st.session_state.image_path).convert("RGB")
            original, heat, overlay = gradcam(img)
            if original is not None:
                a, b, c = st.columns(3)
                with a:
                    st.image(original, caption="Detected Face", use_container_width=True)
                with b:
                    st.image(heat, caption="Grad-CAM Heatmap", use_container_width=True)
                with c:
                    st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)

                st.markdown(
                    '<div class="explain-note">◉ Grad-CAM highlights the regions that most influenced the visual model’s decision.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning("No face detected for Grad-CAM.")
        except Exception as e:
            st.warning(f"Grad-CAM could not be generated: {e}")

        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# VIDEO MODE
# ============================================================

else:

    st.markdown('<div class="section-label">UPLOAD VIDEO</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload video",
        type=["mp4", "mov", "avi", "mkv"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.markdown("""
        <div class="empty-state">
            <div style="font-size:35px">🎥</div>
            <div class="empty-title">Upload a video</div>
            <div>Upload a video with its audio track for multimodal analysis.</div>
        </div>
        """, unsafe_allow_html=True)
    else:

        path = save_upload(uploaded)
        st.session_state.video_path = path

        st.video(path)

        if st.button("🔍 Analyze Video", use_container_width=True):
            with st.spinner("Running multimodal analysis..."):

                frame = first_frame(path)
                if frame is None:
                    st.error("Could not read the video.")
                    st.stop()

                frame_path = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".jpg",
                ).name
                frame.save(frame_path)

                image_result = fusion.predict_image(frame_path)
                video_result = fusion.predict_video(path)

                audio_path = fusion.extract_audio(path)

                if audio_path:
                    audio_result = fusion.predict_audio(audio_path)
                    audio_available = True
                else:
                    audio_result = {
                        "real": 0.5,
                        "fake": 0.5,
                        "prediction": "NO AUDIO",
                    }
                    audio_available = False

                final, confidence, fake_avg, real_avg, fake_votes, real_votes, agreement = decision_results(
                    image_result,
                    video_result,
                    audio_result,
                    audio_available,
                )

                st.session_state.analysis_done = True
                st.session_state.image_result = image_result
                st.session_state.video_result = video_result
                st.session_state.audio_result = audio_result
                st.session_state.audio_available = audio_available
                st.session_state.video_path = path
                st.session_state.audio_path = audio_path
                st.session_state.final = final
                st.session_state.confidence = confidence
                st.session_state.fake_avg = fake_avg
                st.session_state.real_avg = real_avg
                st.session_state.fake_votes = fake_votes
                st.session_state.real_votes = real_votes
                st.session_state.agreement = agreement
                st.rerun()

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    if st.session_state.get("analysis_done") and "video_result" in st.session_state:

        image_result = st.session_state.image_result
        video_result = st.session_state.video_result
        audio_result = st.session_state.audio_result
        audio_available = st.session_state.get("audio_available", False)

        final = st.session_state.final
        confidence = st.session_state.confidence
        fake_avg = st.session_state.fake_avg
        fake_votes = st.session_state.fake_votes
        real_votes = st.session_state.real_votes
        agreement = st.session_state.agreement

        risk = fake_avg * 100
        final_class = "" if final == "REAL" else ""
        risk_class = "real" if final == "REAL" else ""

        risk_text = "Low" if risk < 35 else ("Medium" if risk < 70 else "High")

        st.markdown(
            f"""
            <div class="result-card {final_class}">
                <div class="final-small">FINAL RESULT</div>
                <div class="final-title {risk_class}">
                    {'🟢 REAL VIDEO' if final == 'REAL' else '🔴 DEEPFAKE DETECTED'}
                </div>
                <div class="final-desc">
                    {'The video appears to be authentic based on the multimodal analysis.'
                     if final == 'REAL'
                     else 'The video is likely to be AI-generated or manipulated.'}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Risk panel
        st.markdown(
            f"""
            <div class="panel">
                <div class="risk-title">RISK LEVEL</div>
                <div class="risk-score">{risk:.0f} / 100</div>
                <div class="risk-label">Deepfake Risk</div>
                <div class="risk-track">
                    <div class="risk-fill {risk_class}" style="width:{risk:.1f}%"></div>
                </div>
                <div class="scale"><span>0</span><span>{risk_text}</span><span>100</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(
                f'<div class="mini-card"><div class="mini-label">AI Confidence</div><div class="mini-value">{confidence*100:.1f}%</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="mini-card"><div class="mini-label">Models Agree</div><div class="mini-value">{agreement} / {2 + int(audio_available)}</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                '<div class="mini-card"><div class="mini-label">Analysis Status</div><div class="mini-value">Complete</div></div>',
                unsafe_allow_html=True,
            )

        # ----------------------------------------------------
        # MODEL BREAKDOWN
        # ----------------------------------------------------

        st.markdown('<div class="panel"><div class="panel-title">MODEL ANALYSIS BREAKDOWN</div>',
                    unsafe_allow_html=True)

        if audio_available:
            a, b, c = st.columns(3)
        else:
            a, b = st.columns(2)

        with a:
            model_card(
                "Image Analysis (ResNet18)",
                "▣",
                image_result["prediction"],
                image_result["fake"],
            )

        with b:
            model_card(
                "Video Analysis (CNN + LSTM)",
                "▣",
                video_result["prediction"],
                video_result["fake"],
            )

        if audio_available:
            with c:
                model_card(
                    "Audio Analysis (MFCC + CNN)",
                    "◉",
                    audio_result["prediction"],
                    audio_result["fake"],
                )

        st.markdown('</div>', unsafe_allow_html=True)

        # ----------------------------------------------------
        # GRAD-CAM
        # ----------------------------------------------------

        st.markdown('<div class="panel"><div class="panel-title">EXPLAINABLE AI - VISUAL (GRAD-CAM)</div>',
                    unsafe_allow_html=True)

        try:
            frame = first_frame(st.session_state.video_path)
            original, heat, overlay = gradcam(frame)

            if original is not None:
                a, b, c = st.columns(3)
                with a:
                    st.image(original, caption="Original Frame (Detected Face)", use_container_width=True)
                with b:
                    st.image(heat, caption="Grad-CAM Heatmap", use_container_width=True)
                with c:
                    st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)

                st.markdown(
                    '<div class="explain-note">◉ Grad-CAM highlights the regions that most influenced the visual model’s decision.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning("No face detected for Grad-CAM.")
        except Exception as e:
            st.warning(f"Grad-CAM unavailable: {e}")

        st.markdown('</div>', unsafe_allow_html=True)

        # ----------------------------------------------------
        # AUDIO EXPLANATION
        # ----------------------------------------------------

        if audio_available and st.session_state.get("audio_path"):
            st.markdown('<div class="panel"><div class="panel-title">EXPLAINABLE AI - AUDIO (MFCC)</div>',
                        unsafe_allow_html=True)

            try:
                fig = mfcc_figure(st.session_state.audio_path)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                st.markdown(
                    '<div class="explain-note">◉ The audio model analyzes spectral patterns of speech. Higher fake probability indicates stronger inconsistencies in the learned audio characteristics.</div>',
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.warning(f"MFCC visualization unavailable: {e}")

            st.markdown('</div>', unsafe_allow_html=True)

        # ----------------------------------------------------
        # VIDEO EVIDENCE
        # ----------------------------------------------------

        st.markdown('<div class="panel"><div class="panel-title">VIDEO EVIDENCE - SAMPLED FRAMES</div>',
                    unsafe_allow_html=True)

        frames = sample_frames(st.session_state.video_path, 6)

        if frames:
            cols = st.columns(6)
            for i, frame in enumerate(frames):
                with cols[i]:
                    st.image(frame, caption=f"Frame {i+1}", use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ----------------------------------------------------
        # DECISION SUMMARY
        # ----------------------------------------------------

        st.markdown('<div class="panel"><div class="panel-title">DECISION SUMMARY</div>',
                    unsafe_allow_html=True)

        count = 3 if audio_available else 2
        cols = st.columns(5)

        values = [
            (str(real_votes), "Real Votes", "real"),
            (str(fake_votes), "Deepfake Votes", "fake"),
            (f"{agreement} / {count}", "Agreement", ""),
            (final, "Final Decision", "fake" if final == "DEEPFAKE" else "real"),
            (f"{confidence*100:.1f}%", "AI Confidence", ""),
        ]

        for col, (value, label, cls) in zip(cols, values):
            with col:
                color = "#ff4d5d" if cls == "fake" else ("#2bd89d" if cls == "real" else "#edf1ff")
                st.markdown(
                    f"""
                    <div class="mini-card" style="text-align:center">
                        <div class="mini-label">{label}</div>
                        <div class="mini-value" style="color:{color}">{value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="footer-note">Note: This is an AI-assisted assessment, not absolute proof.</div>',
            unsafe_allow_html=True,
        )
