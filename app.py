from __future__ import annotations

import hashlib
import csv
import io
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best (3).pt"
TRACKER_PATH = APP_DIR / "airspace_botsort.yaml"
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]
INFERENCE_SIZE = 704
DUPLICATE_IOU_THRESHOLD = 0.85
CLASS_COLORS = {
    "drone": (0, 0, 255),
    "bird": (0, 255, 0),
}
MODEL_LOCK = Lock()


@dataclass
class TrackSummary:
    track_id: int
    frames_seen: int = 0
    confidence_sum: float = 0.0
    max_confidence: float = 0.0
    class_scores: dict[int, float] = field(default_factory=dict)
    committed_class_id: int | None = None
    first_frame: int | None = None
    last_frame: int | None = None
    last_center: tuple[float, float] | None = None
    path_length: float = 0.0
    max_speed: float = 0.0

    @property
    def stable_class_id(self) -> int:
        if self.committed_class_id is not None:
            return self.committed_class_id
        return max(self.class_scores, key=self.class_scores.get)

    @property
    def class_agreement(self) -> float:
        total_score = sum(self.class_scores.values())
        return self.class_scores[self.stable_class_id] / total_score

    def update_class(self, class_id: int, confidence: float) -> None:
        self.class_scores[class_id] = self.class_scores.get(class_id, 0.0) + confidence**2
        candidate_class_id = max(self.class_scores, key=self.class_scores.get)
        if self.committed_class_id is None and self.frames_seen >= 3:
            self.committed_class_id = candidate_class_id
        elif (
            self.committed_class_id is not None
            and candidate_class_id != self.committed_class_id
            and self.class_scores[candidate_class_id]
            >= self.class_scores[self.committed_class_id] * 1.25
        ):
            self.committed_class_id = candidate_class_id

    def update_motion(self, center: tuple[float, float], frame_index: int, fps: float) -> None:
        if self.first_frame is None:
            self.first_frame = frame_index
        if self.last_center is not None and self.last_frame is not None:
            elapsed = max((frame_index - self.last_frame) / fps, 0.0)
            distance = math.dist(center, self.last_center)
            self.path_length += distance
            if elapsed > 0:
                self.max_speed = max(self.max_speed, distance / elapsed)
        self.last_center = center
        self.last_frame = frame_index


st.set_page_config(
    page_title="Airspace Detection Monitor",
    page_icon="🚁",
    layout="wide",
)


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def class_names(model: YOLO) -> dict[int, str]:
    names = model.names
    return (
        {int(class_id): str(name) for class_id, name in names.items()}
        if isinstance(names, dict)
        else {class_id: str(name) for class_id, name in enumerate(names)}
    )


def create_video_writer(
    output_path: str,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(
        "OpenCV could not create a browser-compatible MP4 video. "
        "Install an H.264-enabled OpenCV or FFmpeg build."
    )


def box_iou(first: object, second: object) -> float:
    first_box = [float(value) for value in first]
    second_box = [float(value) for value in second]
    x1 = max(first_box[0], second_box[0])
    y1 = max(first_box[1], second_box[1])
    x2 = min(first_box[2], second_box[2])
    y2 = min(first_box[3], second_box[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first_box[2] - first_box[0]) * max(
        0.0,
        first_box[3] - first_box[1],
    )
    second_area = max(0.0, second_box[2] - second_box[0]) * max(
        0.0,
        second_box[3] - second_box[1],
    )
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def unique_track_indices(
    coordinates: object,
    classes: object,
    confidences: object,
) -> list[int]:
    ordered_indices = sorted(
        range(len(confidences)),
        key=lambda index: float(confidences[index]),
        reverse=True,
    )
    kept_indices: list[int] = []
    for index in ordered_indices:
        duplicate = any(
            int(classes[index]) == int(classes[kept_index])
            and box_iou(
                coordinates[index],
                coordinates[kept_index],
            )
            >= DUPLICATE_IOU_THRESHOLD
            for kept_index in kept_indices
        )
        if not duplicate:
            kept_indices.append(index)
    return kept_indices


def build_track_report(
    summaries: dict[int, TrackSummary],
    names: dict[int, str],
    fps: float,
) -> list[dict[str, object]]:
    report = []
    for summary in sorted(summaries.values(), key=lambda item: item.track_id):
        duration_frames = (summary.last_frame or 0) - (summary.first_frame or 0) + 1
        duration = max(duration_frames / fps, 1 / fps)
        class_id = summary.stable_class_id
        report.append(
            {
                "Track ID": summary.track_id,
                "Class": names.get(class_id, str(class_id)),
                "Frames tracked": summary.frames_seen,
                "Average confidence": round(summary.confidence_sum / summary.frames_seen, 3),
                "Maximum confidence": round(summary.max_confidence, 3),
                "Class agreement": round(summary.class_agreement, 3),
                "Track quality": "confirmed" if summary.frames_seen >= 3 else "short",
                "Duration (s)": round(duration, 2),
                "Path (px)": round(summary.path_length, 1),
                "Max speed (px/s)": round(summary.max_speed, 1),
                "Motion": "moving" if summary.path_length / duration >= 5 else "stationary",
            }
        )
    return report


def process_video(
    input_path: str,
    output_path: str,
    model: YOLO,
    names: dict[int, str],
    confidence: float,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    model.predictor = None
    if model.task != "detect":
        raise RuntimeError(
            f"This app expects a standard detection model, but received task {model.task!r}."
        )
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the uploaded video.")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("The uploaded video has no readable frame dimensions.")
    fps = fps if math.isfinite(fps) and fps > 0 else 30.0
    total_frames = max(total_frames, 1)

    try:
        writer = create_video_writer(output_path, fps, width, height)
    except RuntimeError:
        cap.release()
        raise

    track_summaries: dict[int, TrackSummary] = {}
    progress = st.progress(0.0)
    status = st.empty()
    frame_count = 0
    frames_with_detections = 0
    peak_visible_tracks = 0
    progress_step = max(total_frames // 100, 1)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(
                frame,
                persist=True,
                conf=confidence,
                imgsz=INFERENCE_SIZE,
                tracker=str(TRACKER_PATH),
                verbose=False,
            )
            boxes = results[0].boxes

            if boxes is not None and boxes.id is not None:
                coordinates = boxes.xyxy.cpu().numpy()
                track_ids = boxes.id.cpu().numpy().astype(int)
                classes = boxes.cls.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()
                visible_track_ids: set[int] = set()

                for index in unique_track_indices(
                    coordinates,
                    classes,
                    confidences,
                ):
                    box = coordinates[index]
                    track_id = int(track_ids[index])
                    class_id = int(classes[index])
                    score = float(confidences[index])
                    visible_track_ids.add(track_id)
                    x1, y1, x2, y2 = box.astype(int)
                    summary = track_summaries.setdefault(
                        track_id,
                        TrackSummary(track_id=track_id),
                    )
                    summary.frames_seen += 1
                    summary.confidence_sum += score
                    summary.max_confidence = max(summary.max_confidence, score)
                    summary.update_class(class_id, score)
                    summary.update_motion(
                        ((x1 + x2) / 2, (y1 + y2) / 2),
                        frame_count,
                        fps,
                    )

                    stable_name = names.get(
                        summary.stable_class_id,
                        f"class {summary.stable_class_id}",
                    )
                    color = CLASS_COLORS.get(stable_name.lower(), (255, 180, 0))
                    label = f"{stable_name.upper()} | ID {track_id} | {score:.0%}"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )
                if visible_track_ids:
                    frames_with_detections += 1
                    peak_visible_tracks = max(
                        peak_visible_tracks,
                        len(visible_track_ids),
                    )

            writer.write(frame)
            frame_count += 1
            if frame_count % progress_step == 0 or frame_count == total_frames:
                progress.progress(min(frame_count / total_frames, 1.0))
                status.text(f"Processing frame {frame_count} of {total_frames}")
    finally:
        cap.release()
        writer.release()
        progress.empty()
        status.empty()
    return build_track_report(track_summaries, names, fps), {
        "Processed frames": frame_count,
        "Frames with detections": frames_with_detections,
        "Peak visible tracks": peak_visible_tracks,
    }


def validate_processed_video(path: str) -> None:
    output = Path(path)
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError("The processed video was empty.")
    probe = cv2.VideoCapture(path)
    try:
        if not probe.isOpened() or int(probe.get(cv2.CAP_PROP_FRAME_COUNT)) <= 0:
            raise RuntimeError("The processed video could not be decoded.")
    finally:
        probe.release()


def probe_video(path: str) -> tuple[int, int, float, int]:
    probe = cv2.VideoCapture(path)
    if not probe.isOpened():
        probe.release()
        raise RuntimeError("The uploaded video could not be decoded.")
    info = (int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)), int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)), probe.get(cv2.CAP_PROP_FPS), int(probe.get(cv2.CAP_PROP_FRAME_COUNT)))
    probe.release()
    if info[0] <= 0 or info[1] <= 0:
        raise RuntimeError("The uploaded video could not be decoded.")
    return info[0], info[1], info[2] if math.isfinite(info[2]) and info[2] > 0 else 30.0, max(info[3], 0)


def report_csv(report: list[dict[str, object]]) -> str:
    if not report:
        return ""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(report[0]))
    writer.writeheader()
    writer.writerows(report)
    return buffer.getvalue()


def analyze_image(
    image_bytes: bytes,
    model: YOLO,
    confidence: float,
) -> tuple[bytes, int]:
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("The image could not be decoded.")
    with MODEL_LOCK:
        result = model.predict(
            image,
            conf=confidence,
            imgsz=INFERENCE_SIZE,
            verbose=False,
        )[0]
    detections = len(result.boxes) if result.boxes is not None else 0
    success, encoded = cv2.imencode(".jpg", result.plot())
    if not success:
        raise RuntimeError("The annotated image could not be created.")
    return encoded.tobytes(), detections


st.title("🚁 AI Airspace Detection Monitor")
st.caption(
    "Detect, classify, and track birds and drones with persistent IDs, confidence "
    "history, and class-agreement reporting."
)

if not MODEL_PATH.exists():
    st.error(f"Model not found: {MODEL_PATH.name}")
    st.stop()
if not TRACKER_PATH.exists():
    st.error(f"Tracker configuration not found: {TRACKER_PATH.name}")
    st.stop()

with st.sidebar:
    st.header("System configuration")
    confidence = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    st.success(f"Model loaded: {MODEL_PATH.name}")

try:
    model = load_model(str(MODEL_PATH))
    names = class_names(model)
    if model.task != "detect":
        raise RuntimeError(
            f"Expected a standard detection model, received task {model.task!r}."
        )
except Exception as error:
    st.error(f"Could not load the YOLO model: {error}")
    st.stop()

with st.sidebar:
    st.info(f"Classes: {', '.join(names.values())}")
    st.info("Tracker: BoT-SORT with persistent IDs")

st.subheader("Image detection")
image_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if image_file is not None:
    try:
        annotated_image, detection_count = analyze_image(
            image_file.getvalue(),
            model,
            confidence,
        )
        st.image(annotated_image, caption=f"{detection_count} detection(s)")
        st.download_button(
            "Download annotated image",
            data=annotated_image,
            file_name="airspace_detection.jpg",
            mime="image/jpeg",
        )
    except Exception as error:
        st.error(f"Image processing failed: {error}")

uploaded_file = st.file_uploader("Upload surveillance video", type=VIDEO_TYPES)

if uploaded_file is not None:
    uploaded_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    input_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    input_path = input_file.name
    output_path = output_file.name
    input_file.write(uploaded_bytes)
    input_file.close()
    output_file.close()

    try:
        width, height, input_fps, input_frames = probe_video(input_path)

        st.subheader("Processing video")
        model_signature = (
            MODEL_PATH.stat().st_mtime_ns,
            MODEL_PATH.stat().st_size,
            TRACKER_PATH.stat().st_mtime_ns,
        )
        processing_key = (
            hashlib.sha256(uploaded_bytes).hexdigest(),
            confidence,
            model_signature,
        )
        cache_ready = all(
            key in st.session_state
            for key in (
                "processed_video_bytes",
                "track_report",
                "run_metadata",
            )
        )
        if st.session_state.get("processing_key") != processing_key or not cache_ready:
            started_at = time.perf_counter()
            with MODEL_LOCK:
                track_report, video_stats = process_video(
                    input_path,
                    output_path,
                    model,
                    names,
                    confidence,
                )
            processing_seconds = max(time.perf_counter() - started_at, 0.001)
            validate_processed_video(output_path)
            with open(output_path, "rb") as processed_video:
                st.session_state["processed_video_bytes"] = processed_video.read()
            st.session_state["track_report"] = track_report
            st.session_state["run_metadata"] = {
                "Model": MODEL_PATH.name,
                "Tracker": TRACKER_PATH.name,
                "Input resolution": f"{width}x{height}",
                "Input FPS": round(input_fps, 2),
                "Input frames": input_frames,
                **video_stats,
                "Processing time (s)": round(processing_seconds, 2),
                "Processing FPS": round(input_frames / processing_seconds, 2)
                if input_frames
                else None,
                "Confidence threshold": confidence,
            }
            st.session_state["processing_key"] = processing_key

        st.subheader("Analyzed footage")
        video_bytes = st.session_state["processed_video_bytes"]
        st.video(video_bytes, format="video/mp4")
        st.download_button(
            "Download processed video",
            data=video_bytes,
            file_name=f"{Path(uploaded_file.name).stem}_analyzed.mp4",
            mime="video/mp4",
        )

        st.subheader("Track report")
        st.caption(
            "Track IDs are identities created across the video, not the number of "
            "objects visible at one time. A single object can receive a new ID after "
            "a missed detection or occlusion."
        )
        track_report = st.session_state["track_report"]
        run_metadata = st.session_state["run_metadata"]
        metadata_column, report_column = st.columns(2)
        metadata_column.metric(
            "Input video",
            run_metadata["Input resolution"],
            f'{run_metadata["Input FPS"]} FPS',
        )
        metadata_column.metric(
            "Processing speed",
            f'{run_metadata["Processing FPS"]} FPS',
            f'{run_metadata["Processing time (s)"]} seconds',
        )
        metadata_column.metric(
            "Peak visible objects",
            run_metadata["Peak visible tracks"],
            f'{run_metadata["Frames with detections"]} frames with detections',
        )
        report_column.download_button(
            "Download track report (CSV)",
            data=report_csv(track_report),
            file_name=f"{Path(uploaded_file.name).stem}_tracks.csv",
            mime="text/csv",
        )
        report_column.download_button(
            "Download run report (JSON)",
            data=json.dumps(
                {"metadata": run_metadata, "tracks": track_report},
                indent=2,
            ),
            file_name=f"{Path(uploaded_file.name).stem}_run.json",
            mime="application/json",
        )
        with st.expander("Technical run details"):
            st.write(
                f"**Model:** {run_metadata['Model']}  \n"
                f"**Tracker:** {run_metadata['Tracker']}  \n"
                f"**Frames analyzed:** {run_metadata['Input frames']}  \n"
                f"**Peak visible tracks:** {run_metadata['Peak visible tracks']}  \n"
                f"**Confidence threshold:** {run_metadata['Confidence threshold']}"
            )
        if track_report:
            drone_tracks = sum(
                str(row["Class"]).lower() == "drone" for row in track_report
            )
            bird_tracks = sum(
                str(row["Class"]).lower() == "bird" for row in track_report
            )
            confirmed_tracks = sum(
                row["Track quality"] == "confirmed" for row in track_report
            )
            metric_one, metric_two, metric_three, metric_four = st.columns(4)
            metric_one.metric("Track IDs", len(track_report))
            metric_two.metric("Drone tracks", drone_tracks)
            metric_three.metric("Bird tracks", bird_tracks)
            metric_four.metric("Confirmed tracks", confirmed_tracks)
            st.dataframe(track_report, width="stretch", hide_index=True)
        else:
            st.info("No tracked objects were found in this video.")
    except Exception as error:
        st.error(f"Video processing failed: {error}")
    finally:
        for path in (input_path, output_path):
            try:
                os.unlink(path)
            except OSError:
                pass
