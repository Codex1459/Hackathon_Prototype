"""Real-time neonatal facial pain detection with ONNX Runtime and MediaPipe Face Mesh.

Reads webcam (or video/image) frames, converts to 3-channel grayscale, crops
the baby's face using MediaPipe FaceLandmarker (Face Mesh), runs ONNX inference
with a 15-frame rolling probability smoother, extracts clinical facial pain cues
(squeezed eyes, furrowed/bulging brow, wide-open stretched mouth), and emits
structured JSON caregiver alerts when Mild/Moderate/Severe pain persists >= 2.5s.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_ONNX_PATH = ROOT_DIR / "models" / "neonatal_pain_best.onnx"
DEFAULT_META_PATH = ROOT_DIR / "models" / "model_meta.json"
DEFAULT_LANDMARKER_PATH = ROOT_DIR / "models" / "mediapipe" / "face_landmarker.task"

CLINICAL_CLASSES = ("No_Pain", "Mild", "Moderate", "Severe")
CLINICAL_CLASS_TO_ID = {name: idx for idx, name in enumerate(CLINICAL_CLASSES)}
PAIN_CLASSES = {"Mild", "Moderate", "Severe"}

ROLLING_WINDOW = 15
PERSISTENCE_SECONDS = 2.5
IMG_SIZE = 224


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def load_model_class_order(
    session: ort.InferenceSession,
    meta_path: Path,
) -> list[str]:
    """Resolve the ONNX output index -> class name ordering safely."""
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        idx_map = meta.get("model_idx_to_name", {})
        if idx_map:
            return [idx_map[str(i)] for i in range(len(idx_map))]

    custom_meta = session.get_modelmeta().custom_metadata_map
    if "names" in custom_meta:
        # Ultralytics embeds Python dict string like "{0: 'Mild', 1: 'Moderate', ...}"
        import ast

        parsed = ast.literal_eval(custom_meta["names"])
        return [str(parsed[i]) for i in range(len(parsed))]

    # Ultralytics ImageFolder sorts class names alphabetically
    return sorted(CLINICAL_CLASSES)


def create_onnx_session(onnx_path: Path) -> ort.InferenceSession:
    """Initialize ONNX Runtime with CUDA acceleration and CPU fallback."""
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found at {onnx_path}")

    available = ort.get_available_providers()
    preferred = [
        p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available
    ]
    if not preferred:
        preferred = available
    ort.set_default_logger_severity(4)
    try:
        return ort.InferenceSession(str(onnx_path), providers=preferred)
    finally:
        ort.set_default_logger_severity(2)


def create_face_landmarker(model_path: Path) -> vision.FaceLandmarker:
    """Initialize MediaPipe FaceLandmarker (Face Mesh) for image/frame processing."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"MediaPipe FaceLandmarker task file not found at {model_path}"
        )
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.30,
        min_face_presence_confidence=0.30,
    )
    return vision.FaceLandmarker.create_from_options(options)


def extract_clinical_cues(
    landmarks: list[object],
    frame_w: int,
    frame_h: int,
) -> dict[str, object]:
    """Extract neonatal facial pain cues from 468+ MediaPipe Face Mesh landmarks."""
    pts = [(lm.x * frame_w, lm.y * frame_h) for lm in landmarks]

    inter_ocular = max(1e-5, _dist(pts[33], pts[263]))
    face_width = max(1e-5, _dist(pts[234], pts[454]))
    face_height = max(1e-5, _dist(pts[10], pts[152]))

    # Eye Aspect Ratio (EAR): lower values indicate squeezed/tightly shut eyes
    left_ear = (
        _dist(pts[159], pts[145]) + _dist(pts[158], pts[153])
    ) / (2.0 * max(1e-5, _dist(pts[33], pts[133])))
    right_ear = (
        _dist(pts[386], pts[374]) + _dist(pts[385], pts[380])
    ) / (2.0 * max(1e-5, _dist(pts[362], pts[263])))
    avg_ear = (left_ear + right_ear) / 2.0

    # Brow Furrow / Bulge: inner-brow squeeze and brow-to-eye vertical compression
    inner_brow_ratio = _dist(pts[107], pts[336]) / inter_ocular
    brow_eye_ratio = (
        (_dist(pts[105], pts[159]) + _dist(pts[334], pts[386])) / 2.0
    ) / inter_ocular

    # Mouth Opening & Horizontal Stretch
    mouth_width = max(1e-5, _dist(pts[61], pts[291]))
    mouth_open = _dist(pts[13], pts[14])
    mouth_aspect_ratio = mouth_open / mouth_width
    mouth_height_ratio = mouth_open / face_height
    mouth_stretch_ratio = mouth_width / face_width

    squeezed_eyes = avg_ear < 0.21
    furrowed_brow = inner_brow_ratio < 0.36 or brow_eye_ratio < 0.16
    wide_open_mouth = (
        mouth_aspect_ratio > 0.32
        or mouth_height_ratio > 0.085
        or (mouth_stretch_ratio > 0.44 and mouth_aspect_ratio > 0.18)
    )

    reasons: list[str] = []
    if squeezed_eyes:
        reasons.append("tightly squeezed eyes")
    if furrowed_brow:
        reasons.append("furrowed/bulging brow")
    if wide_open_mouth:
        reasons.append("wide-open stretched mouth")

    return {
        "squeezed_eyes": squeezed_eyes,
        "furrowed_brow": furrowed_brow,
        "wide_open_mouth": wide_open_mouth,
        "metrics": {
            "eye_aspect_ratio": round(avg_ear, 3),
            "inner_brow_ratio": round(inner_brow_ratio, 3),
            "brow_eye_ratio": round(brow_eye_ratio, 3),
            "mouth_aspect_ratio": round(mouth_aspect_ratio, 3),
            "mouth_stretch_ratio": round(mouth_stretch_ratio, 3),
        },
        "observed_cues": reasons,
    }


def crop_face_from_landmarks(
    image_bgr: np.ndarray,
    landmarks: list[object] | None,
) -> np.ndarray:
    """Crop tightly around Face Mesh landmarks, falling back to square center crop."""
    h, w = image_bgr.shape[:2]
    if not landmarks:
        side = max(1, int(min(h, w) * 0.85))
        y1 = max(0, (h - side) // 2)
        x1 = max(0, (w - side) // 2)
        return image_bgr[y1 : y1 + side, x1 : x1 + side]

    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    box_w = max_x - min_x
    box_h = max_y - min_y
    pad_x = box_w * 0.12
    pad_y = box_h * 0.12

    x1 = max(0, int(min_x - pad_x))
    y1 = max(0, int(min_y - pad_y))
    x2 = min(w, int(max_x + pad_x))
    y2 = min(h, int(max_y + pad_y))

    if (x2 - x1) < 16 or (y2 - y1) < 16:
        side = max(1, int(min(h, w) * 0.85))
        y1 = max(0, (h - side) // 2)
        x1 = max(0, (w - side) // 2)
        return image_bgr[y1 : y1 + side, x1 : x1 + side]

    return image_bgr[y1:y2, x1:x2]


def preprocess_for_onnx(face_rgb_or_bgr: np.ndarray) -> np.ndarray:
    """Convert to 3-channel grayscale, resize to 224x224, and format as NCHW float32."""
    gray = cv2.cvtColor(face_rgb_or_bgr, cv2.COLOR_RGB2GRAY)
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    resized = cv2.resize(gray_3ch, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    chw = np.transpose(resized, (2, 0, 1)).astype(np.float32) / 255.0
    return np.expand_dims(chw, axis=0)


def build_caregiver_reason(
    pain_class: str,
    confidence_pct: float,
    duration_sec: float,
    cues: dict[str, object] | None,
) -> str:
    """Generate a clear, caregiver-friendly explanation for a sustained pain alert."""
    observed = cues.get("observed_cues", []) if cues else []
    if observed:
        cue_text = ", ".join(observed)
        return (
            f"{pain_class} pain detected continuously for {duration_sec:.1f}s "
            f"({confidence_pct:.1f}% confidence) with {cue_text}. "
            f"Please check the infant for discomfort, positioning, feeding, or clinical distress."
        )
    return (
        f"{pain_class} facial expression persisted for {duration_sec:.1f}s "
        f"({confidence_pct:.1f}% confidence) based on facial muscle pattern analysis. "
        f"Please check the infant for comfort or signs of distress."
    )


class NeonatalPainMonitor:
    """Stateful real-time facial pain monitor with 15-frame smoothing and 2.5s alert logic."""

    def __init__(
        self,
        onnx_path: Path = DEFAULT_ONNX_PATH,
        meta_path: Path = DEFAULT_META_PATH,
        landmarker_path: Path = DEFAULT_LANDMARKER_PATH,
        window_size: int = ROLLING_WINDOW,
        persistence_seconds: float = PERSISTENCE_SECONDS,
    ) -> None:
        self.session = create_onnx_session(onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.model_class_order = load_model_class_order(self.session, meta_path)
        self.landmarker = create_face_landmarker(landmarker_path)
        self.prob_buffer: deque[np.ndarray] = deque(maxlen=window_size)
        self.persistence_seconds = persistence_seconds
        self.pain_start_ts: float | None = None
        self.last_alert_ts: float = 0.0

    def close(self) -> None:
        self.landmarker.close()

    def process_frame(
        self,
        frame_rgb: np.ndarray,
        timestamp_sec: float | None = None,
        alert_cooldown_sec: float = 2.5,
    ) -> dict[str, object]:
        """Run Face Mesh crop, ONNX classification, rolling smoothing, and alert evaluation."""
        now = timestamp_sec if timestamp_sec is not None else time.monotonic()
        h, w = frame_rgb.shape[:2]

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        lm_res = self.landmarker.detect(mp_img)
        landmarks = lm_res.face_landmarks[0] if lm_res.face_landmarks else None

        cues = extract_clinical_cues(landmarks, w, h) if landmarks else None
        face_crop = crop_face_from_landmarks(frame_rgb, landmarks)
        tensor = preprocess_for_onnx(face_crop)

        raw_out = self.session.run(None, {self.input_name: tensor})[0][0]
        if not np.isclose(np.sum(raw_out), 1.0, atol=1e-2) or np.any(raw_out < 0.0):
            probs_model_order = _softmax(raw_out)
        else:
            probs_model_order = raw_out.astype(np.float32)

        # Reorder probabilities to canonical CLINICAL_CLASSES order
        prob_map_raw = {
            cls_name: float(probs_model_order[i])
            for i, cls_name in enumerate(self.model_class_order)
        }
        canonical_probs = np.array(
            [prob_map_raw[cls_name] for cls_name in CLINICAL_CLASSES],
            dtype=np.float32,
        )
        self.prob_buffer.append(canonical_probs)

        smoothed_probs = np.mean(self.prob_buffer, axis=0)
        pred_idx = int(np.argmax(smoothed_probs))
        pred_label = CLINICAL_CLASSES[pred_idx]
        confidence_pct = round(float(smoothed_probs[pred_idx]) * 100.0, 2)

        alert_payload: dict[str, object] | None = None
        if pred_label in PAIN_CLASSES:
            if self.pain_start_ts is None:
                self.pain_start_ts = now
            pain_duration = now - self.pain_start_ts
            if pain_duration >= self.persistence_seconds and (
                now - self.last_alert_ts >= alert_cooldown_sec
            ):
                self.last_alert_ts = now
                alert_payload = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "alert_type": "NEONATAL_PAIN_ALERT",
                    "severity": pred_label,
                    "severity_id": CLINICAL_CLASS_TO_ID[pred_label],
                    "confidence_pct": confidence_pct,
                    "persisted_seconds": round(pain_duration, 2),
                    "rolling_window_frames": len(self.prob_buffer),
                    "probabilities": {
                        cls_name: round(float(smoothed_probs[i]), 4)
                        for i, cls_name in enumerate(CLINICAL_CLASSES)
                    },
                    "clinical_cues": {
                        "face_mesh_detected": landmarks is not None,
                        "squeezed_eyes": bool(cues["squeezed_eyes"]) if cues else False,
                        "furrowed_brow": bool(cues["furrowed_brow"]) if cues else False,
                        "wide_open_mouth": bool(cues["wide_open_mouth"]) if cues else False,
                        "landmark_metrics": cues["metrics"] if cues else {},
                    },
                    "caregiver_reason": build_caregiver_reason(
                        pred_label, confidence_pct, pain_duration, cues
                    ),
                }
        else:
            self.pain_start_ts = None

        return {
            "predicted_label": pred_label,
            "predicted_label_id": CLINICAL_CLASS_TO_ID[pred_label],
            "confidence_pct": confidence_pct,
            "smoothed_probabilities": {
                cls_name: round(float(smoothed_probs[i]), 4)
                for i, cls_name in enumerate(CLINICAL_CLASSES)
            },
            "face_mesh_detected": landmarks is not None,
            "clinical_cues": cues,
            "alert": alert_payload,
        }


def run_realtime(
    source: str | int = 0,
    headless: bool = False,
    max_frames: int | None = None,
) -> None:
    """Run live webcam/video monitoring or single-image verification."""
    monitor = NeonatalPainMonitor()
    print(f"ONNX providers active: {monitor.session.get_providers()}")
    print(f"Model class order    : {monitor.model_class_order}")

    try:
        # Support passing a static image path for quick verification
        if isinstance(source, str) and Path(source).is_file() and Path(source).suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }:
            frame_bgr = cv2.imread(source)
            if frame_bgr is None:
                raise RuntimeError(f"Failed to read image: {source}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            # Simulate >= 2.5s sustained exposure across 15 frames for verification
            base_ts = 0.0
            last_result = None
            for step in range(ROLLING_WINDOW):
                last_result = monitor.process_frame(
                    frame_rgb, timestamp_sec=base_ts + step * 0.20, alert_cooldown_sec=0.0
                )
            print(json.dumps(last_result, indent=2))
            return

        cap_source = int(source) if isinstance(source, str) and source.isdigit() else source
        is_live_camera = isinstance(cap_source, int)
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video/webcam source: {source}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if not video_fps or video_fps <= 0:
            video_fps = 30.0

        frame_count = 0
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_count += 1
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                ts = None if is_live_camera else (frame_count / video_fps)
                res = monitor.process_frame(frame_rgb, timestamp_sec=ts)

                if res["alert"] is not None:
                    print(json.dumps(res["alert"], ensure_ascii=False), flush=True)

                if not headless:
                    label_text = (
                        f"{res['predicted_label']} ({res['confidence_pct']:.1f}%)"
                    )
                    color = (0, 200, 0) if res["predicted_label"] == "No_Pain" else (0, 0, 255)
                    cv2.putText(
                        frame_bgr,
                        label_text,
                        (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        color,
                        2,
                    )
                    cv2.imshow("Neonatal Facial Pain Monitor (Press Q to quit)", frame_bgr)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                        break

                if max_frames is not None and frame_count >= max_frames:
                    break
        finally:
            cap.release()
            if not headless:
                cv2.destroyAllWindows()
    finally:
        monitor.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time neonatal facial pain detection with caregiver alerts."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (default: 0), video file path, or test image path.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable OpenCV preview window (useful for automated or SSH runs).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_realtime(source=args.source, headless=args.headless, max_frames=args.max_frames)
