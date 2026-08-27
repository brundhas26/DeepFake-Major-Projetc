import streamlit as st
import subprocess
import sys
import os
import re


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Multimodal Deepfake Detector",
    page_icon="🎭",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("🎭 Multimodal Deepfake Detector")

st.write(
    "AI-based Video + Audio Deepfake Analysis"
)

st.divider()


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_DIR = os.path.join(PROJECT_DIR, "videos")
AUDIO_DIR = os.path.join(PROJECT_DIR, "audio")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

VIDEO_PATH = os.path.join(VIDEO_DIR, "test_video.mp4")

AUDIO_PATH = os.path.join(AUDIO_DIR, "test_audio.wav")

os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"]
)


if uploaded_file is not None:

    # --------------------------------------------------------
    # SAVE UPLOADED VIDEO
    # --------------------------------------------------------

    with open(VIDEO_PATH, "wb") as f:

        f.write(
            uploaded_file.getbuffer()
        )


    st.success(
        f"Video selected: {uploaded_file.name}"
    )


    # --------------------------------------------------------
    # VIDEO PREVIEW
    # --------------------------------------------------------

    st.video(
        VIDEO_PATH
    )


    # ========================================================
    # ANALYZE BUTTON
    # ========================================================

    if st.button(
        "🔍 Analyze Video",
        use_container_width=True
    ):

        st.divider()

        st.info(
            "Analyzing video and audio..."
        )


        # ====================================================
        # RUN VIDEO MODEL
        # ====================================================

        video_status = "REAL"
        video_confidence = 0.0
        video_average = 0.0
        video_highest = 0.0
        video_frame = None

        video_output = ""


        with st.spinner(
            "Running video analysis..."
        ):

            video_process = subprocess.run(

                [
                    sys.executable,
                    os.path.join(PROJECT_DIR, "predict_video_v3.py")
                ],

                capture_output=True,

                text=True
            )


            video_output = (
                video_process.stdout
            )


        if video_process.returncode != 0:

            st.error(
                "Video analysis failed."
            )

            st.code(
                video_process.stderr
            )

            st.stop()


        # ----------------------------------------------------
        # PARSE VIDEO RESULT
        # ----------------------------------------------------

        match = re.search(
            r"FINAL PREDICTION:\s*(DEEPFAKE|REAL)",
            video_output,
            re.IGNORECASE
        )

        if match:

            video_status = (
                match.group(1).upper()
            )


        match = re.search(
            r"FRAME-VOTE CONFIDENCE:\s*([\d.]+)%",
            video_output
        )

        if match:

            video_confidence = float(
                match.group(1)
            )


        match = re.search(
            r"Average Deepfake Score:\s*([\d.]+)%",
            video_output
        )

        if match:

            video_average = float(
                match.group(1)
            )


        match = re.search(
            r"Highest Deepfake Score:\s*([\d.]+)%",
            video_output
        )

        if match:

            video_highest = float(
                match.group(1)
            )


        match = re.search(
            r"Most suspicious video frame:\s*(\d+)",
            video_output,
            re.IGNORECASE
        )

        if match:

            video_frame = int(
                match.group(1)
            )


        # ====================================================
        # EXTRACT AUDIO
        # ====================================================

        with st.spinner(
            "Extracting audio..."
        ):

            audio_extract = subprocess.run(

                [
                    sys.executable,
                    os.path.join(PROJECT_DIR, "extract_audio.py"),
                    VIDEO_PATH
                ],

                capture_output=True,

                text=True
            )


        if audio_extract.returncode != 0:

            st.error(
                "Audio extraction failed."
            )

            st.code(
                audio_extract.stderr
            )

            st.stop()


        # ====================================================
        # RUN AUDIO MODEL
        # ====================================================

        audio_status = "REAL"
        audio_confidence = 0.0
        audio_average = 0.0
        audio_highest = 0.0
        audio_segment = None

        audio_output = ""


        with st.spinner(
            "Running audio analysis..."
        ):

            audio_process = subprocess.run(

                [
                    sys.executable,
                    os.path.join(PROJECT_DIR, "predict_audio_v2.py")
                ],

                capture_output=True,

                text=True
            )


            audio_output = (
                audio_process.stdout
            )


        if audio_process.returncode != 0:

            st.error(
                "Audio analysis failed."
            )

            st.code(
                audio_process.stderr
            )

            st.stop()


        # ----------------------------------------------------
        # PARSE AUDIO RESULT
        # ----------------------------------------------------

        match = re.search(
            r"FINAL AUDIO STATUS:\s*(DEEPFAKE|REAL)",
            audio_output,
            re.IGNORECASE
        )

        if match:

            audio_status = (
                match.group(1).upper()
            )


        match = re.search(
            r"CONFIDENCE:\s*([\d.]+)%",
            audio_output
        )

        if match:

            audio_confidence = float(
                match.group(1)
            )


        match = re.search(
            r"Average Deepfake Score:\s*([\d.]+)%",
            audio_output
        )

        if match:

            audio_average = float(
                match.group(1)
            )


        match = re.search(
            r"Highest Segment Deepfake Score:\s*([\d.]+)%",
            audio_output
        )

        if match:

            audio_highest = float(
                match.group(1)
            )


        # ----------------------------------------------------
        # FIND SUSPICIOUS SEGMENT
        # ----------------------------------------------------

        segments = re.findall(

            r"Segment\s+(\d+):\s+"
            r"Deepfake\s*=\s*([\d.]+)%",

            audio_output
        )


        if segments:

            best_segment = max(

                segments,

                key=lambda x: float(x[1])
            )

            audio_segment = int(
                best_segment[0]
            )


        # ====================================================
        # FINAL MULTIMODAL DECISION
        # ====================================================

        if (
            video_status == "DEEPFAKE"
            and
            audio_status == "DEEPFAKE"
        ):

            final_status = "DEEPFAKE"

            final_confidence = max(
                video_confidence,
                audio_confidence
            )

            interpretation = (
                "Both video and audio contain "
                "strong suspicious evidence."
            )


        elif (
            video_status == "DEEPFAKE"
            or
            audio_status == "DEEPFAKE"
        ):

            final_status = "DEEPFAKE"

            final_confidence = max(
                video_confidence,
                audio_confidence
            )

            interpretation = (
                "One modality contains strong "
                "suspicious evidence."
            )


        else:

            final_status = "REAL"

            final_confidence = min(
                video_confidence,
                audio_confidence
            )

            interpretation = (
                "Neither video nor audio contains "
                "strong suspicious evidence."
            )


        # ====================================================
        # VIDEO ANALYSIS DISPLAY
        # ====================================================

        st.subheader(
            "🎥 Video Analysis"
        )


        col1, col2, col3 = st.columns(3)


        with col1:

            if video_status == "DEEPFAKE":

                st.error(
                    "🔴 DEEPFAKE"
                )

            else:

                st.success(
                    "🟢 REAL"
                )


        with col2:

            st.metric(
                "Confidence",
                f"{video_confidence:.2f}%"
            )


        with col3:

            st.metric(
                "Suspicious Frame",
                str(video_frame)
                if video_frame is not None
                else "N/A"
            )


        st.write(
            f"Average Deepfake Score: "
            f"**{video_average:.2f}%**"
        )


        st.write(
            f"Highest Deepfake Score: "
            f"**{video_highest:.2f}%**"
        )


        st.divider()


        # ====================================================
        # AUDIO ANALYSIS DISPLAY
        # ====================================================

        st.subheader(
            "🎙️ Audio Analysis"
        )


        col1, col2, col3 = st.columns(3)


        with col1:

            if audio_status == "DEEPFAKE":

                st.error(
                    "🔴 DEEPFAKE"
                )

            else:

                st.success(
                    "🟢 REAL"
                )


        with col2:

            st.metric(
                "Confidence",
                f"{audio_confidence:.2f}%"
            )


        with col3:

            st.metric(
                "Suspicious Segment",
                str(audio_segment)
                if audio_segment is not None
                else "N/A"
            )


        st.write(
            f"Average Deepfake Score: "
            f"**{audio_average:.2f}%**"
        )


        st.write(
            f"Highest Deepfake Score: "
            f"**{audio_highest:.2f}%**"
        )


        st.divider()


        # ====================================================
        # FINAL RESULT
        # ====================================================

        st.subheader(
            "🎯 Final Result"
        )


        if final_status == "DEEPFAKE":

            st.error(
                "🔴 FINAL RESULT: DEEPFAKE"
            )

        else:

            st.success(
                "🟢 FINAL RESULT: REAL"
            )


        st.metric(
            "Final Confidence",
            f"{final_confidence:.2f}%"
        )


        st.write(
            interpretation
        )


        st.divider()


        # ====================================================
        # GRAD-CAM
        # ====================================================

        st.subheader(
            "🔍 Grad-CAM Explainability"
        )


        st.write(
            "Grad-CAM highlights the facial regions "
            "that influenced the video model."
        )


        face_path = os.path.join(
            OUTPUT_DIR,
            "best_suspicious_face.jpg"
        )

        heatmap_path = os.path.join(
            OUTPUT_DIR,
            "best_gradcam_heatmap.jpg"
        )

        overlay_path = os.path.join(
            OUTPUT_DIR,
            "best_gradcam_overlay.jpg"
        )


        if (
            os.path.exists(face_path)
            and
            os.path.exists(heatmap_path)
            and
            os.path.exists(overlay_path)
        ):

            col1, col2, col3 = st.columns(3)


            with col1:

                st.image(
                    face_path,
                    caption="Original Face",
                    use_container_width=True
                )


            with col2:

                st.image(
                    heatmap_path,
                    caption="Grad-CAM Heatmap",
                    use_container_width=True
                )


            with col3:

                st.image(
                    overlay_path,
                    caption="Grad-CAM Overlay",
                    use_container_width=True
                )


        else:

            st.warning(
                "Grad-CAM images were not found."
            )


        # ====================================================
        # TECHNICAL DETAILS
        # ====================================================

        with st.expander(
            "🔧 View Technical Analysis"
        ):

            st.write(
                "### Video Model Output"
            )

            st.code(
                video_output
            )


            st.write(
                "### Audio Model Output"
            )

            st.code(
                audio_output
            )


        st.success(
            "✅ Analysis completed successfully."
        )

# This file is a Streamlit application only.
# Do NOT add Flask app.run() code below this point.
