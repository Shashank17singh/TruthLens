"""Celery asynchronous tasks for media inference, URL download, and explanation."""

import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.models import Analysis, AnalysisResult
from backend.app.db.session import SessionLocal
from backend.app.inference.audio import run_audio_inference
from backend.app.inference.image import run_image_inference
from backend.app.inference.text import run_text_inference
from backend.app.storage.minio_client import storage
from backend.app.validation.antivirus import scan_bytes
from backend.app.validation.exif import strip_exif
from backend.app.validation.file_type import (
    detect_audio_type,
    detect_image_type,
)
from backend.app.validation.url_fetch import download_media_from_url
from backend.app.worker.celery_app import celery_app

logger = logging.getLogger(__name__)


def publish_event(analysis_id: str, payload: dict) -> None:
    """Publish event to Redis pub/sub channel for WebSocket broadcast."""
    try:
        from backend.app.core.rate_limit import get_redis_client
        r = get_redis_client()
        if r is None:
            return
        channel = f"analysis:{analysis_id}"
        r.publish(channel, json.dumps(payload))
    except Exception as exc:
        logger.debug("Redis pub/sub publish skipped: %s", exc)


def _set_progress(
    db: Session, analysis: Analysis, analysis_id: str, stage: str, progress: int
) -> None:
    analysis.progress = progress
    db.commit()
    publish_event(analysis_id, {
        "type": "progress", "analysis_id": analysis_id, "stage": stage, "progress": progress
    })


def _start_analysis(
    db: Session, analysis: Analysis, analysis_id: str, stage: str, progress: int
) -> None:
    analysis.status = "processing"
    analysis.started_at = datetime.now(UTC)
    _set_progress(db, analysis, analysis_id, stage, progress)


def _store_artefacts(analysis_id: str, result_data: dict, artefacts: dict[str, bytes]) -> dict[str, str]:
    artefact_keys = {}
    for filename, data in artefacts.items():
        key = f"artefacts/{analysis_id}/{filename}"
        storage.put_object(key, data, content_type="image/png")
        artefact_keys[filename.split(".")[0]] = key

    result_data["details"]["artefacts"] = artefact_keys
    return artefact_keys


def _save_result(
    db: Session, analysis: Analysis, analysis_id: str, result_data: dict, artefact_keys: dict[str, str]
) -> None:
    result_row = AnalysisResult(
        analysis_id=analysis_id,
        model_name=result_data["model_name"],
        model_version=result_data["model_version"],
        probability=result_data["probability"],
        decision_threshold=result_data["decision_threshold"],
        verdict=result_data["verdict"],
        confidence_low=result_data["confidence_band"]["low"],
        confidence_high=result_data["confidence_band"]["high"],
        explanation=result_data["explanation"],
        details=result_data["details"],
        artefacts=artefact_keys,
        latency_ms=result_data["latency_ms"],
    )
    db.add(result_row)

    analysis.status = "completed"
    analysis.progress = 100
    analysis.completed_at = datetime.now(UTC)
    db.commit()

    publish_event(analysis_id, {"type": "completed", "analysis_id": analysis_id})


def _mark_failed(
    db: Session, analysis: Analysis | None, analysis_id: str, code: str, exc: Exception
) -> None:
    message = str(exc)
    if analysis is not None:
        analysis.status = "failed"
        analysis.error_code = code
        analysis.error_message = message
        db.commit()
    publish_event(analysis_id, {
        "type": "failed", "analysis_id": analysis_id, "error": {"code": code, "message": message}
    })


def _analyze_upload(analysis_id: str, modality: Literal["image", "audio", "text"]) -> None:
    db = SessionLocal()
    analysis = None
    try:
        analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
        if analysis is None:
            return
        _start_analysis(db, analysis, analysis_id, "validating", 20)

        if not analysis.object_key:
            label = {"image": "Media file", "audio": "Audio file", "text": "Text payload"}[modality]
            raise ValueError(f"{label} not found in storage.")
        payload = storage.get_object(analysis.object_key)
        if modality == "text":
            content = payload.decode("utf-8")
        elif not scan_bytes(payload):
            raise ValueError("File failed security check: potential threat detected.")

        publish_event(analysis_id, {"type": "progress", "analysis_id": analysis_id, "stage": "inference", "progress": 50})
        if modality == "text":
            result, artefacts = run_text_inference(content)
        elif modality == "image":
            result, artefacts = run_image_inference(payload)
        else:
            result, artefacts = run_audio_inference(payload)

        _set_progress(db, analysis, analysis_id, "saving", 80)
        keys = {} if modality == "text" else _store_artefacts(analysis_id, result, artefacts)
        _save_result(db, analysis, analysis_id, result, keys)
    except Exception as exc:
        logger.exception("Error in analyze_%s_task for %s: %s", modality, analysis_id, exc)
        _mark_failed(db, analysis, analysis_id, "processing_error", exc)
    finally:
        db.close()


@celery_app.task(name="backend.app.worker.tasks.analyze_image_task")
def analyze_image_task(analysis_id: str) -> None:
    _analyze_upload(analysis_id, "image")


@celery_app.task(name="backend.app.worker.tasks.analyze_audio_task")
def analyze_audio_task(analysis_id: str) -> None:
    _analyze_upload(analysis_id, "audio")


@celery_app.task(name="backend.app.worker.tasks.analyze_text_task")
def analyze_text_task(analysis_id: str) -> None:
    _analyze_upload(analysis_id, "text")


@celery_app.task(name="backend.app.worker.tasks.analyze_url_task")
def analyze_url_task(analysis_id: str) -> None:
    db = SessionLocal()
    analysis = None
    try:
        analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
        if not analysis or not analysis.source_url:
            return

        _start_analysis(db, analysis, analysis_id, "fetching", 10)

        # Download from URL with SSRF checks
        # Max bytes allows up to 25 MB (max of image/audio)
        max_bytes = max(settings.MAX_IMAGE_BYTES, settings.MAX_AUDIO_BYTES)
        data, final_url = download_media_from_url(analysis.source_url, max_bytes=max_bytes)

        _set_progress(db, analysis, analysis_id, "validating", 25)

        # Antivirus
        if not scan_bytes(data):
            raise ValueError("File failed security check: potential threat detected.")

        # Detect modality
        image_mime = detect_image_type(data)
        audio_mime = detect_audio_type(data)

        if image_mime:
            modality = "image"
            mime_type = image_mime
            if len(data) > settings.MAX_IMAGE_BYTES:
                raise ValueError(f"Image exceeds size limit of {settings.MAX_IMAGE_BYTES} bytes.")
            clean_bytes = strip_exif(data, mime_type)
        elif audio_mime:
            modality = "audio"
            mime_type = audio_mime
            if len(data) > settings.MAX_AUDIO_BYTES:
                raise ValueError(f"Audio exceeds size limit of {settings.MAX_AUDIO_BYTES} bytes.")
            clean_bytes = data
        else:
            raise ValueError("Downloaded file is not a supported image or audio format.")

        sha256_hash = hashlib.sha256(data).hexdigest()
        ext = mime_type.split("/")[-1]
        object_key = f"uploads/{analysis_id}/downloaded.{ext}"
        storage.put_object(object_key, clean_bytes, content_type=mime_type)

        analysis.modality = modality
        analysis.mime_type = mime_type
        analysis.size_bytes = len(data)
        analysis.sha256 = sha256_hash
        analysis.object_key = object_key
        db.commit()

        # Run corresponding inference
        if modality == "image":
            analyze_image_task(analysis_id)
        else:
            analyze_audio_task(analysis_id)

    except Exception as exc:
        logger.exception("Error in analyze_url_task for %s: %s", analysis_id, exc)
        _mark_failed(db, analysis, analysis_id, "url_download_failed", exc)
    finally:
        db.close()
