"""Dedicated Pneumonia chest X-ray prediction service (Phase 8)."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from io import BytesIO
import json
import logging
from pathlib import Path
import threading
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import get_settings
from app.services import session_store, tabular_predictor

logger = logging.getLogger(__name__)

MODELS_ROOT = Path(__file__).resolve().parent.parent.parent / "models"
PNEUMONIA_DIR = MODELS_ROOT / "pneumonia"
DEFAULT_MODEL_PATH = PNEUMONIA_DIR / "InceptionV3_best.keras"
DEFAULT_META_PATH = PNEUMONIA_DIR / "meta.json"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_PIL_FORMATS = {"JPEG", "PNG"}
INPUT_SIZE = (299, 299)


class PneumoniaPredictionError(Exception):
    """Raised when Pneumonia image validation, model loading, or inference fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _load_meta(meta_path: Path) -> dict[str, Any]:
    """Load Pneumonia metadata JSON if present."""
    if not meta_path.exists():
        return {
            "disease": "pneumonia",
            "display_name": "Pneumonia (Chest X-Ray)",
            "model_filename": "InceptionV3_best.keras",
            "loading_strategy": "lazy",
            "class_labels": {"0": "NORMAL", "1": "PNEUMONIA"},
        }
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] 2D heatmap to RGB uint8 without external plotting libs."""
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


class PneumoniaService:
    """Thread-safe lazy-loading predictor for InceptionV3 chest X-ray classification."""

    def __init__(
        self,
        model_path: Path | None = None,
        meta_path: Path | None = None,
    ) -> None:
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.meta_path = meta_path or DEFAULT_META_PATH
        self.meta: dict[str, Any] = _load_meta(self.meta_path)
        self.status: str = "unloaded"  # "unloaded", "ready", "error"
        self.error: str | None = None
        self.model: Any = None
        self._tf: Any = None
        self._preprocess_fn: Any = None
        self._lock = threading.Lock()
        self._inference_semaphore = threading.Semaphore(1)

    def get_status_info(self) -> dict[str, Any]:
        """Return current model status and metadata without triggering model load."""
        return {
            "disease": "pneumonia",
            "display_name": self.meta.get("display_name", "Pneumonia (Chest X-Ray)"),
            "status": self.status,
            "loading_strategy": self.meta.get("loading_strategy", "lazy"),
            "error": self.error,
            "model_filename": self.model_path.name,
            "artifact_exists": self.model_path.exists(),
        }

    def _ensure_loaded(self) -> None:
        """Lazy-load TensorFlow and the InceptionV3 .keras artifact once per process."""
        if self.status == "ready" and self.model is not None:
            return

        with self._lock:
            if self.status == "ready" and self.model is not None:
                return
            try:
                if not self.model_path.exists():
                    raise FileNotFoundError(
                        f"Pneumonia model artifact not found: {self.model_path.name}"
                    )

                import tensorflow as tf
                from tensorflow.keras.applications.inception_v3 import preprocess_input

                self._tf = tf
                self._preprocess_fn = preprocess_input
                self.model = tf.keras.models.load_model(self.model_path, compile=False)
                self.status = "ready"
                self.error = None
                logger.info("Lazy-loaded Pneumonia model '%s'.", self.model_path.name)
            except Exception as exc:
                self.status = "error"
                self.error = f"Failed to load Pneumonia model: {exc}"
                logger.exception("Failed to lazy-load Pneumonia model")
                raise PneumoniaPredictionError(self.error, status_code=503) from exc

    def validate_and_preprocess(self, filename: str, raw_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
        """Validate uploaded image bytes and preprocess to (1, 299, 299, 3) for InceptionV3."""
        safe_name = Path(filename or "").name
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise PneumoniaPredictionError(
                f"Unsupported image format '{ext or 'unknown'}'. Allowed formats: JPG, JPEG, PNG.",
                status_code=400,
            )

        if not raw_bytes:
            raise PneumoniaPredictionError("Uploaded image file is empty.", status_code=400)

        settings = get_settings()
        max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
        if len(raw_bytes) > max_bytes:
            raise PneumoniaPredictionError(
                f"Image exceeds maximum upload size of {settings.MAX_UPLOAD_MB} MB.",
                status_code=400,
            )

        try:
            with Image.open(BytesIO(raw_bytes)) as probe:
                detected_format = (probe.format or "").upper()
                if detected_format not in SUPPORTED_PIL_FORMATS:
                    raise PneumoniaPredictionError(
                        f"File content is not a valid JPEG or PNG image (detected: {detected_format or 'unknown'}).",
                        status_code=400,
                    )
                probe.verify()

            with Image.open(BytesIO(raw_bytes)) as img:
                img.load()
                if img.width <= 0 or img.height <= 0:
                    raise PneumoniaPredictionError("Image has invalid dimensions.", status_code=400)
                rgb_img = img.convert("RGB")
                resized_img = rgb_img.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
        except PneumoniaPredictionError:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise PneumoniaPredictionError(
                f"Corrupted or unreadable image file: {exc}",
                status_code=400,
            ) from exc

        arr = np.asarray(resized_img, dtype=np.float32)
        batch = np.expand_dims(arr, axis=0)

        if self._preprocess_fn is not None:
            processed = self._preprocess_fn(batch.copy())
        else:
            # Exact equivalent of keras.applications.inception_v3.preprocess_input
            processed = (batch / 127.5) - 1.0

        return processed, resized_img

    def _try_generate_gradcam(self, batch: np.ndarray, resized_rgb: Image.Image) -> tuple[bool, str | None, str | None]:
        """Attempt Grad-CAM overlay using the nested inception_v3 final conv feature map."""
        if self._tf is None or self.model is None:
            return False, None, "Grad-CAM unavailable without TensorFlow runtime."

        try:
            tf = self._tf
            base_model = self.model.get_layer("inception_v3")
            last_conv_layer = None
            for candidate_name in ("mixed10",):
                try:
                    last_conv_layer = base_model.get_layer(candidate_name)
                    break
                except ValueError:
                    continue

            if last_conv_layer is None:
                for layer in reversed(base_model.layers):
                    output_shape = getattr(layer, "output_shape", None)
                    if isinstance(output_shape, tuple) and len(output_shape) == 4:
                        last_conv_layer = layer
                        break

            if last_conv_layer is None:
                return False, None, "Final convolutional layer not found in nested inception_v3 model."

            feature_extractor = tf.keras.Model(
                inputs=base_model.inputs,
                outputs=last_conv_layer.output,
            )

            # Collect remaining classification head layers after inception_v3
            head_layers = []
            seen_base = False
            for layer in self.model.layers:
                if layer.name == "inception_v3":
                    seen_base = True
                    continue
                if seen_base:
                    head_layers.append(layer)

            x_tensor = tf.convert_to_tensor(batch, dtype=tf.float32)
            with tf.GradientTape() as tape:
                conv_outputs = feature_extractor(x_tensor, training=False)
                tape.watch(conv_outputs)
                x = conv_outputs
                for head_layer in head_layers:
                    if "dropout" in head_layer.name.lower():
                        x = head_layer(x, training=False)
                    else:
                        x = head_layer(x)
                pneumonia_score = x[:, 0]

            grads = tape.gradient(pneumonia_score, conv_outputs)
            if grads is None:
                return False, None, "Grad-CAM gradients were unavailable for this model graph."

            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_map = conv_outputs[0]
            heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
            heatmap = tf.maximum(heatmap, 0)
            max_val = tf.reduce_max(heatmap)
            if float(max_val) > 0.0:
                heatmap = heatmap / max_val
            heatmap_np = heatmap.numpy()

            heatmap_img = Image.fromarray((heatmap_np * 255.0).astype(np.uint8)).resize(
                INPUT_SIZE, Image.Resampling.BILINEAR
            )
            norm_heat = np.asarray(heatmap_img, dtype=np.float32) / 255.0
            colored_heat = Image.fromarray(_jet_colormap(norm_heat)).convert("RGBA")
            base_rgba = resized_rgb.convert("RGBA")
            blended = Image.blend(base_rgba, colored_heat, alpha=0.38).convert("RGB")

            buf = BytesIO()
            blended.save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return True, encoded, f"Grad-CAM computed from layer '{last_conv_layer.name}'."
        except Exception as exc:
            logger.warning("Grad-CAM generation skipped: %s", exc)
            return False, None, f"Grad-CAM unavailable: {exc}"

    def predict_image(
        self,
        filename: str,
        raw_bytes: bytes,
        session_id: str | None = None,
        include_gradcam: bool = True,
    ) -> dict[str, Any]:
        """Validate, preprocess, lazy-load if needed, and predict Pneumonia vs Normal."""
        self._ensure_loaded()
        batch, resized_rgb = self.validate_and_preprocess(filename, raw_bytes)

        acquired = self._inference_semaphore.acquire(timeout=60)
        if not acquired:
            raise PneumoniaPredictionError(
                "Pneumonia inference is currently busy; please retry in a moment.",
                status_code=503,
            )

        try:
            preds = self.model.predict(batch, verbose=0)
            raw_prob = float(np.asarray(preds).reshape(-1)[0])
            pneumonia_prob = float(np.clip(raw_prob, 0.0, 1.0))
            normal_prob = float(np.clip(1.0 - pneumonia_prob, 0.0, 1.0))

            predicted_class = 1 if pneumonia_prob >= 0.5 else 0
            class_labels = self.meta.get("class_labels", {"0": "NORMAL", "1": "PNEUMONIA"})
            label = str(class_labels.get(str(predicted_class), "PNEUMONIA" if predicted_class == 1 else "NORMAL"))
            confidence = pneumonia_prob if predicted_class == 1 else normal_prob

            if predicted_class == 1:
                interpretation = (
                    f"The model predicts '{label}' with {confidence * 100:.1f}% confidence. "
                    "Please consult a qualified radiologist or clinician for medical evaluation."
                )
            else:
                interpretation = (
                    f"The model predicts '{label}' with {confidence * 100:.1f}% confidence "
                    f"(Pneumonia probability: {pneumonia_prob * 100:.1f}%)."
                )

            gradcam_available = False
            gradcam_b64 = None
            gradcam_note = "Grad-CAM not requested."
            if include_gradcam:
                gradcam_available, gradcam_b64, gradcam_note = self._try_generate_gradcam(batch, resized_rgb)

            result = {
                "disease": "pneumonia",
                "filename": Path(filename or "upload.png").name,
                "raw_class": str(predicted_class),
                "label": label,
                "probability": round(confidence, 4),
                "normal_probability": round(normal_prob, 4),
                "pneumonia_probability": round(pneumonia_prob, 4),
                "probabilities": {
                    str(class_labels.get("0", "NORMAL")): round(normal_prob, 4),
                    str(class_labels.get("1", "PNEUMONIA")): round(pneumonia_prob, 4),
                },
                "interpretation": interpretation,
                "disclaimer": tabular_predictor.MEDICAL_DISCLAIMER,
                "gradcam_available": gradcam_available,
                "gradcam_image_base64": gradcam_b64,
                "gradcam_note": gradcam_note,
                "details": {
                    "model_type": self.meta.get("model_type", "InceptionV3"),
                    "input_shape": [299, 299, 3],
                    "preprocessing": "RGB + inception_v3.preprocess_input",
                },
            }

            if session_store.is_valid_session_id(session_id):
                # Save lightweight prediction summary and sanitized PNG artifacts in the session directory
                summary = {
                    **{k: v for k, v in result.items() if k != "gradcam_image_base64"},
                    "predicted_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
                session_store.save_disease_prediction(session_id, "pneumonia", summary)

                with Image.open(BytesIO(raw_bytes)) as orig_img:
                    orig_img.load()
                    orig_buf = BytesIO()
                    orig_img.convert("RGB").save(orig_buf, format="PNG")
                    orig_png_bytes = orig_buf.getvalue()

                grad_png_bytes = base64.b64decode(gradcam_b64) if gradcam_b64 else None
                session_store.save_pneumonia_images(session_id, orig_png_bytes, grad_png_bytes)

            return result
        except PneumoniaPredictionError:
            raise
        except Exception as exc:
            logger.exception("Pneumonia prediction failed")
            raise PneumoniaPredictionError(f"Pneumonia prediction failed: {exc}", status_code=500) from exc
        finally:
            self._inference_semaphore.release()


pneumonia_service = PneumoniaService()
