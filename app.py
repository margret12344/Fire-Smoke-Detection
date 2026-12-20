
import tempfile
import threading
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase
)

from detector import FireSmokeDetector


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

st.title("Fire & Smoke Detection System")

st.caption(
    "AI-powered Fire and Smoke Object Detection using YOLOv8"
)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_PATH = Path("models/best.pt")


@st.cache_resource
def load_detector():

    return FireSmokeDetector(
        model_path=MODEL_PATH,
        confidence=0.25
    )


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)

st.sidebar.markdown("---")

st.sidebar.info(
    "This is an educational computer vision system. "
    "It is not a replacement for certified fire alarm systems."
)


# ==========================================
# MODEL LOADING
# ==========================================

if not MODEL_PATH.exists():

    st.warning(
        "The trained model has not been added yet."
    )

    st.write(
        "After training, place the best.pt file inside:"
    )

    st.code("models/best.pt")

    st.stop()


try:

    detector = load_detector()

    detector.set_confidence(confidence)

except Exception as error:

    st.error(f"Could not load the model: {error}")

    st.stop()


# ==========================================
# SUMMARY DISPLAY
# ==========================================

def show_summary(summary):

    col1, col2 = st.columns(2)

    col1.metric(
        "Fire Detections",
        summary["Fire"]
    )

    col2.metric(
        "Smoke Detections",
        summary["Smoke"]
    )

    if summary["Fire"] > 0:

        st.error("WARNING: Fire detected!")

    if summary["Smoke"] > 0:

        st.warning("WARNING: Smoke detected!")

    if summary["Fire"] == 0 and summary["Smoke"] == 0:

        st.success("No Fire or Smoke detected.")


# ==========================================
# MEDIA STATISTICS
# ==========================================

def create_statistics():

    return {
        "Fire": 0,
        "Smoke": 0,
        "frames_with_fire": 0,
        "frames_with_smoke": 0,
        "frames_with_detection": 0,
        "max_fire_in_frame": 0,
        "max_smoke_in_frame": 0
    }


def update_statistics(stats, summary):

    stats["Fire"] += summary["Fire"]
    stats["Smoke"] += summary["Smoke"]

    if summary["Fire"] > 0:
        stats["frames_with_fire"] += 1

    if summary["Smoke"] > 0:
        stats["frames_with_smoke"] += 1

    if summary["Fire"] > 0 or summary["Smoke"] > 0:
        stats["frames_with_detection"] += 1

    stats["max_fire_in_frame"] = max(
        stats["max_fire_in_frame"],
        summary["Fire"]
    )

    stats["max_smoke_in_frame"] = max(
        stats["max_smoke_in_frame"],
        summary["Smoke"]
    )


def show_media_results(stats, frame_count):

    st.subheader("Detection Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Frames",
        frame_count
    )

    col2.metric(
        "Frames with Detection",
        stats["frames_with_detection"]
    )

    col3.metric(
        "Detection Events",
        stats["Fire"] + stats["Smoke"]
    )

    st.markdown("### Class Statistics")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Fire Detection Events",
            stats["Fire"]
        )

        st.metric(
            "Frames Containing Fire",
            stats["frames_with_fire"]
        )

        st.metric(
            "Maximum Fire Detections in One Frame",
            stats["max_fire_in_frame"]
        )

    with col2:

        st.metric(
            "Smoke Detection Events",
            stats["Smoke"]
        )

        st.metric(
            "Frames Containing Smoke",
            stats["frames_with_smoke"]
        )

        st.metric(
            "Maximum Smoke Detections in One Frame",
            stats["max_smoke_in_frame"]
        )

    st.markdown("### Detection Distribution")

    st.bar_chart({
        "Detections": {
            "Fire": stats["Fire"],
            "Smoke": stats["Smoke"]
        }
    })

    if stats["Fire"] > 0:
        st.error("Fire detected in the media!")

    if stats["Smoke"] > 0:
        st.warning("Smoke detected in the media!")

    if stats["Fire"] == 0 and stats["Smoke"] == 0:
        st.success("No Fire or Smoke detected.")


# ==========================================
# VIDEO PROCESSING
# ==========================================

def process_video(input_path, output_path):

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open the uploaded video."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    success, frame = cap.read()

    if not success:

        cap.release()

        raise RuntimeError(
            "The uploaded video contains no readable frames."
        )

    height, width = frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            "Could not create the output video."
        )

    stats = create_statistics()

    frame_count = 0

    progress_bar = st.progress(0)

    status_text = st.empty()

    try:

        while success:

            annotated_frame, detections, summary = (
                detector.detect_frame(frame)
            )

            writer.write(annotated_frame)

            update_statistics(stats, summary)

            frame_count += 1

            if total_frames > 0:

                progress = min(
                    frame_count / total_frames,
                    1.0
                )

                progress_bar.progress(progress)

            status_text.write(
                f"Processing frame: {frame_count}/{total_frames}"
            )

            success, frame = cap.read()

    finally:

        cap.release()
        writer.release()

    progress_bar.progress(1.0)

    status_text.success(
        "Video processing completed!"
    )

    return stats, frame_count


# ==========================================
# LIVE CAMERA PROCESSOR
# ==========================================

class CameraProcessor(VideoProcessorBase):

    def __init__(self):

        self.stats = create_statistics()

        self.frame_count = 0

        self.lock = threading.Lock()

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        annotated_frame, detections, summary = (
            detector.detect_frame(image)
        )

        with self.lock:

            self.frame_count += 1

            update_statistics(
                self.stats,
                summary
            )

        return av.VideoFrame.from_ndarray(
            annotated_frame,
            format="bgr24"
        )

    def get_report(self):

        with self.lock:

            return (
                self.stats.copy(),
                self.frame_count
            )


# ==========================================
# MAIN INTERFACE
# ==========================================

tab_image, tab_video, tab_camera = st.tabs(
    [
        "Image Detection",
        "Video Detection",
        "Live Camera Detection"
    ]
)


# ==========================================
# IMAGE DETECTION
# ==========================================

with tab_image:

    st.subheader("Upload an Image")

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
            "webp"
        ],
        key="image_upload"
    )

    if uploaded_image is not None:

        file_bytes = uploaded_image.getvalue()

        image_array = cv2.imdecode(
            np.frombuffer(
                file_bytes,
                dtype=np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        if image_array is None:

            st.error(
                "Could not read the uploaded image."
            )

        else:

            if st.button(
                "Detect Fire & Smoke",
                key="detect_image"
            ):

                with st.spinner(
                    "Analyzing image..."
                ):

                    annotated_frame, detections, summary = (
                        detector.detect_image(image_array)
                    )

                original_rgb = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_BGR2RGB
                )

                annotated_rgb = cv2.cvtColor(
                    annotated_frame,
                    cv2.COLOR_BGR2RGB
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader("Original Image")

                    st.image(
                        original_rgb,
                        use_container_width=True
                    )

                with col2:

                    st.subheader("Detection Result")

                    st.image(
                        annotated_rgb,
                        use_container_width=True
                    )

                st.markdown("---")

                st.subheader("Detection Summary")

                show_summary(summary)

                st.markdown("### Detected Objects")

                if detections:

                    st.dataframe(
                        detections,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No Fire or Smoke objects were detected."
                    )


# ==========================================
# VIDEO DETECTION
# ==========================================

with tab_video:

    st.subheader("Upload a Video")

    uploaded_video = st.file_uploader(
        "Choose a video",
        type=[
            "mp4",
            "avi",
            "mov",
            "mkv"
        ],
        key="video_upload"
    )

    if uploaded_video is not None:

        st.video(
            uploaded_video.getvalue()
        )

        if st.button(
            "Analyze Video",
            key="detect_video"
        ):

            input_path = None
            output_path = None

            try:

                # Save uploaded video temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_video.name).suffix
                ) as input_file:

                    input_file.write(
                        uploaded_video.getvalue()
                    )

                    input_path = Path(
                        input_file.name
                    )

                # Create temporary output video
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as output_file:

                    output_path = Path(
                        output_file.name
                    )

                # Process video
                with st.spinner(
                    "Processing video..."
                ):

                    stats, frame_count = process_video(
                        input_path,
                        output_path
                    )

                st.markdown("---")

                st.subheader(
                    "Video Detection Results"
                )

                show_media_results(
                    stats,
                    frame_count
                )

                # Display processed video
                st.subheader(
                    "Processed Video"
                )

                video_bytes = output_path.read_bytes()

                st.video(video_bytes)

                # Download processed video
                st.download_button(
                    label="Download Processed Video",
                    data=video_bytes,
                    file_name="fire_smoke_detection.mp4",
                    mime="video/mp4"
                )

            except Exception as error:

                st.error(
                    f"Video processing failed: {error}"
                )

            finally:

                # Remove temporary files
                for temp_path in [
                    input_path,
                    output_path
                ]:

                    if temp_path and temp_path.exists():

                        temp_path.unlink()


# ==========================================
# LIVE CAMERA DETECTION
# ==========================================

with tab_camera:

    st.subheader("Live Fire & Smoke Detection")

    st.write(
        "Start your camera to detect Fire and Smoke in real time."
    )

    ctx = webrtc_streamer(
        key="fire-smoke-camera",
        video_processor_factory=CameraProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    if ctx.video_processor is not None:

        st.markdown("---")

        st.subheader("Camera Detection Report")

        if st.button(
            "Show Camera Report",
            key="camera_report"
        ):

            stats, frame_count = (
                ctx.video_processor.get_report()
            )

            show_media_results(
                stats,
                frame_count
            )