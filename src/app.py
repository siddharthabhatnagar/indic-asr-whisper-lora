"""FastAPI inference server for fine-tuned Whisper (PyTorch or faster-whisper CTranslate2).

Environment variables:
    ASR_BACKEND        : "hf" (default) or "ct2"
    ASR_MODEL_PATH     : local path or HF repo id (default: "openai/whisper-small")
    ASR_LANGUAGE       : Whisper language name ("hindi", "gujarati", "english")

Run locally:
    uvicorn src.app:app --host 0.0.0.0 --port 8000
"""

import io
import os
import time
from typing import Any, Dict, Optional

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from .config import DEFAULT_MODEL_ID, TARGET_SAMPLE_RATE
from .text_utils import normalize_asr_text

BACKEND = os.getenv("ASR_BACKEND", "hf").lower()
MODEL_PATH = os.getenv("ASR_MODEL_PATH", DEFAULT_MODEL_ID)
DEFAULT_LANGUAGE = os.getenv("ASR_LANGUAGE", "hindi")
_ISO_LANG_MAP = {"hindi": "hi", "gujarati": "gu", "english": "en"}

app = FastAPI(
    title="Indic Real-Time ASR API",
    description="Transcribe Hindi, Gujarati, or Indian English audio using Whisper LoRA / CTranslate2.",
    version="1.0.0",
)

_STATE: Dict[str, Any] = {"loaded": False, "backend": BACKEND, "model_path": MODEL_PATH}


def _load_model_once() -> None:
    if _STATE["loaded"]:
        return

    if BACKEND == "ct2":
        from faster_whisper import WhisperModel
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "int8" if device == "cpu" else "float16"
        _STATE["model"] = WhisperModel(MODEL_PATH, device=device, compute_type=compute_type)
        _STATE["device"] = device
        _STATE["compute_type"] = compute_type
    else:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        _STATE["processor"] = WhisperProcessor.from_pretrained(MODEL_PATH)
        _STATE["model"] = WhisperForConditionalGeneration.from_pretrained(
            MODEL_PATH, torch_dtype=dtype
        ).to(device)
        _STATE["model"].eval()
        _STATE["device"] = device
        _STATE["dtype"] = dtype

    _STATE["loaded"] = True


def _decode_audio_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded audio bytes to mono float32 waveform at 16 kHz."""
    try:
        audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != TARGET_SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
        return np.asarray(audio, dtype=np.float32)
    except Exception:
        # Fallback to librosa for formats soundfile may not decode directly (e.g., mp3/m4a)
        try:
            audio, _ = librosa.load(io.BytesIO(raw_bytes), sr=TARGET_SAMPLE_RATE, mono=True)
            return np.asarray(audio, dtype=np.float32)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not decode audio file: {exc}",
            ) from exc


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "backend": BACKEND,
        "model_path": MODEL_PATH,
        "default_language": DEFAULT_LANGUAGE,
        "model_loaded": _STATE["loaded"],
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: Optional[str] = Query(default=None, description="hindi | gujarati | english"),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    audio = _decode_audio_bytes(raw_bytes)
    duration_sec = float(len(audio)) / float(TARGET_SAMPLE_RATE)
    if duration_sec < 0.05:
        raise HTTPException(status_code=400, detail="Audio clip is too short (<50 ms).")

    _load_model_once()
    lang = (language or DEFAULT_LANGUAGE).lower()

    if BACKEND == "ct2":
        iso_lang = _ISO_LANG_MAP.get(lang, lang if len(lang) == 2 else None)
        t0 = time.perf_counter()
        segments, info = _STATE["model"].transcribe(audio, language=iso_lang, beam_size=1)
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
        infer_sec = time.perf_counter() - t0
        detected_lang = getattr(info, "language", iso_lang or lang)
    else:
        import torch

        processor = _STATE["processor"]
        model = _STATE["model"]
        device = _STATE["device"]
        dtype = _STATE["dtype"]

        feats = processor(
            audio, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(device=device, dtype=dtype)

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred_ids = model.generate(
                feats,
                language=lang,
                task="transcribe",
                max_new_tokens=225,
            )
        if device == "cuda":
            torch.cuda.synchronize()
        infer_sec = time.perf_counter() - t0
        transcript = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        detected_lang = lang

    return {
        "filename": file.filename,
        "backend": BACKEND,
        "device": _STATE["device"],
        "language": detected_lang,
        "transcript": transcript,
        "transcript_normalized": normalize_asr_text(transcript),
        "duration_sec": round(duration_sec, 3),
        "inference_ms": round(infer_sec * 1000.0, 2),
        "rtf": round(infer_sec / duration_sec, 4),
    }
