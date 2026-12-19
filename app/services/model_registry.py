"""Thread-safe model registry for Phase 7 tabular disease models (CKD & Diabetes)."""

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import threading
from typing import Any

import joblib

logger = logging.getLogger(__name__)

MODELS_ROOT = Path(__file__).resolve().parent.parent.parent / "models"
SUPPORTED_TABULAR_DISEASES = ("ckd", "diabetes")


class ModelRegistryError(Exception):
    """Raised when a disease model or its metadata is unavailable."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class DiseaseBundle:
    """Holds schema, metadata, loading strategy, lock, and loaded model for one disease."""

    disease: str
    model_path: Path
    loading_strategy: str = "eager"  # "eager" or "lazy"
    status: str = "unloaded"  # "unloaded", "ready", "error"
    error: str | None = None
    model: Any = None
    feature_schema: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    inference_semaphore: threading.Semaphore = field(default_factory=lambda: threading.Semaphore(2))


class ModelRegistry:
    """Manages loading and thread-safe access to disease prediction models."""

    def __init__(self, models_root: Path | None = None) -> None:
        self.models_root = models_root or MODELS_ROOT
        self._bundles: dict[str, DiseaseBundle] = {}

    def initialize(self) -> None:
        """Load schemas/metadata for all diseases and eager-load configured models."""
        for disease in SUPPORTED_TABULAR_DISEASES:
            ddir = self.models_root / disease
            schema_path = ddir / "feature_schema.json"
            meta_path = ddir / "meta.json"

            try:
                if not schema_path.exists() or not meta_path.exists():
                    raise FileNotFoundError(
                        f"Missing feature_schema.json or meta.json in {ddir}"
                    )
                feature_schema = json.loads(schema_path.read_text(encoding="utf-8"))
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                model_filename = meta.get("model_filename")
                if not model_filename:
                    raise ValueError(f"meta.json for '{disease}' does not specify 'model_filename'.")

                strategy = meta.get("loading_strategy", "eager")
                bundle = DiseaseBundle(
                    disease=disease,
                    model_path=ddir / model_filename,
                    loading_strategy=strategy,
                    status="unloaded",
                    feature_schema=feature_schema,
                    meta=meta,
                )
            except Exception as exc:
                logger.exception("Failed to initialize metadata for disease '%s'", disease)
                bundle = DiseaseBundle(
                    disease=disease,
                    model_path=ddir / "unknown.pkl",
                    status="error",
                    error=str(exc),
                )

            self._bundles[disease] = bundle

            if bundle.status != "error" and bundle.loading_strategy == "eager":
                self._load_bundle(bundle)

    def _load_bundle(self, bundle: DiseaseBundle) -> None:
        """Load the model artifact from disk into memory once (caller holds lock or startup)."""
        if bundle.status == "ready" and bundle.model is not None:
            return
        try:
            if not bundle.model_path.exists():
                raise FileNotFoundError(f"Model file not found: {bundle.model_path.name}")
            bundle.model = joblib.load(bundle.model_path)
            bundle.status = "ready"
            bundle.error = None
            logger.info("Loaded '%s' model from %s", bundle.disease, bundle.model_path.name)
        except Exception as exc:
            bundle.model = None
            bundle.status = "error"
            bundle.error = f"Failed to load model '{bundle.disease}': {exc}"
            logger.exception("Failed to load model for '%s'", bundle.disease)

    def get_bundle_info(self, disease: str) -> DiseaseBundle:
        """Return bundle metadata/schema without triggering lazy model loading."""
        if disease not in self._bundles:
            raise ModelRegistryError(f"Unknown disease '{disease}'.", status_code=404)
        return self._bundles[disease]

    def get_ready_bundle(self, disease: str) -> DiseaseBundle:
        """Return bundle with loaded model, performing thread-safe lazy loading if needed."""
        bundle = self.get_bundle_info(disease)
        if bundle.status == "ready" and bundle.model is not None:
            return bundle
        if bundle.status == "error":
            raise ModelRegistryError(bundle.error or f"Model '{disease}' is unavailable.", status_code=503)

        with bundle.lock:
            if bundle.status == "ready" and bundle.model is not None:
                return bundle
            if bundle.status == "error":
                raise ModelRegistryError(bundle.error or f"Model '{disease}' is unavailable.", status_code=503)
            self._load_bundle(bundle)

        if bundle.status != "ready" or bundle.model is None:
            raise ModelRegistryError(bundle.error or f"Model '{disease}' failed to load.", status_code=503)
        return bundle

    def list_statuses(self) -> dict[str, dict[str, Any]]:
        """Return status summary for all registered diseases without triggering lazy loads."""
        summary: dict[str, dict[str, Any]] = {}
        for disease, b in self._bundles.items():
            summary[disease] = {
                "disease": disease,
                "display_name": b.meta.get("display_name", disease.upper()),
                "model_type": b.meta.get("model_type", "Unknown"),
                "loading_strategy": b.loading_strategy,
                "status": b.status,
                "error": b.error,
                "feature_count": len(b.feature_schema.get("features", [])),
            }
        return summary
