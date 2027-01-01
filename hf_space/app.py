"""Hindi ASR Studio — Interactive Gradio Web App (personal project).

Loads the public fine-tuned model `Bhatnagarbrand/whisper-small-fleurs-hi-lora`
and optionally compares it side-by-side with the pretrained `openai/whisper-small` baseline.

Runs cleanly on:
  - Hugging Face Spaces (ZeroGPU or CPU)
  - Local machine (`python app.py`)
  - Gradio 5.x and Gradio 6.x
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# Optional ZeroGPU decorator support on Hugging Face Spaces
try:
    import spaces  # type: ignore

    GPU_DECORATOR = spaces.GPU(duration=60)
except Exception:
    def GPU_DECORATOR(fn):  # type: ignore
        return fn

FINETUNED_MODEL_ID = os.getenv(
    "ASR_FINETUNED_MODEL", "Bhatnagarbrand/whisper-small-fleurs-hi-lora"
)
BASE_MODEL_ID = os.getenv("ASR_BASE_MODEL", "openai/whisper-small")
LANGUAGE = "hindi"
TARGET_SR = 16000
CHUNK_SEC = 30.0
MAX_NEW_TOKENS = 225

_CACHE: Dict[str, object] = {}


def _get_device_and_dtype() -> Tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def _load_processor(model_id: str) -> WhisperProcessor:
    """Load WhisperProcessor with safe fallback if preprocessor_config.json is absent."""
    try:
        return WhisperProcessor.from_pretrained(model_id, language=LANGUAGE, task="transcribe")
    except Exception:
        return WhisperProcessor.from_pretrained(BASE_MODEL_ID, language=LANGUAGE, task="transcribe")


def _get_model(kind: str) -> Tuple[WhisperForConditionalGeneration, WhisperProcessor, str, torch.dtype]:
    """Lazily load and cache either the fine-tuned or baseline Whisper model."""
    device, dtype = _get_device_and_dtype()
    cache_key = f"{kind}_{device}"
    if cache_key in _CACHE:
        model, proc = _CACHE[cache_key]  # type: ignore[misc]
        return model, proc, device, dtype

    model_id = FINETUNED_MODEL_ID if kind == "finetuned" else BASE_MODEL_ID
    proc = _load_processor(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=dtype
    ).to(device)
    model.eval()
    _CACHE[cache_key] = (model, proc)
    return model, proc, device, dtype


def _chunk_audio(audio: np.ndarray, sr: int = TARGET_SR, chunk_sec: float = CHUNK_SEC) -> List[np.ndarray]:
    """Split audio longer than Whisper's 30s context window into non-overlapping chunks."""
    chunk_len = int(sr * chunk_sec)
    if len(audio) <= chunk_len:
        return [audio]
    chunks: List[np.ndarray] = []
    for start in range(0, len(audio), chunk_len):
        segment = audio[start : start + chunk_len]
        if len(segment) >= int(sr * 0.25):
            chunks.append(segment)
    return chunks or [audio]


def _run_whisper(
    kind: str, audio: np.ndarray
) -> Tuple[str, float, str]:
    """Transcribe mono 16 kHz waveform with chunking and return (text, latency_ms, device_label)."""
    model, proc, device, dtype = _get_model(kind)
    chunks = _chunk_audio(audio, TARGET_SR, CHUNK_SEC)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    pieces: List[str] = []
    with torch.inference_mode():
        for chunk in chunks:
            feats = proc(
                chunk, sampling_rate=TARGET_SR, return_tensors="pt"
            ).input_features.to(device=device, dtype=dtype)
            pred_ids = model.generate(
                feats,
                language=LANGUAGE,
                task="transcribe",
                max_new_tokens=MAX_NEW_TOKENS,
            )
            txt = proc.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            if txt:
                pieces.append(txt)

    if device == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    device_label = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    return " ".join(pieces).strip(), latency_ms, device_label


def _load_audio_16k(audio_path: str) -> np.ndarray:
    """Decode audio reliably: try soundfile first (WAV/FLAC/OGG), fallback to librosa/ffmpeg."""
    try:
        audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != TARGET_SR and len(audio) > 0:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        return np.asarray(audio, dtype=np.float32)
    except Exception:
        audio, _ = librosa.load(audio_path, sr=TARGET_SR, mono=True)
        return np.asarray(audio, dtype=np.float32)


@GPU_DECORATOR
def transcribe_audio(
    audio_path: Optional[str], compare_baseline: bool = True
) -> Tuple[str, str, str]:
    if not audio_path:
        return (
            "",
            "",
            "No audio received. Wait 1s after stopping recording (or open the direct `.hf.space` URL if the browser blocked the microphone).",
        )

    try:
        audio = _load_audio_16k(audio_path)
    except Exception as exc:
        return "", "", f"Could not read audio file: {exc}"

    audio = np.asarray(audio, dtype=np.float32)
    duration_sec = float(len(audio)) / float(TARGET_SR)
    if duration_sec < 0.1:
        return "", "", "Audio clip is too short (<0.1s). Please record a slightly longer phrase."

    ft_text, ft_ms, device_label = _run_whisper("finetuned", audio)
    ft_rtf = (ft_ms / 1000.0) / duration_sec

    chunks_count = len(_chunk_audio(audio, TARGET_SR, CHUNK_SEC))
    stats_parts = [
        f"**Audio:** `{duration_sec:.2f}s` ({chunks_count} chunk{'s' if chunks_count > 1 else ''})",
        f"**Device:** `{device_label}`",
        f"**Fine-Tuned:** `{ft_ms:.0f} ms` (RTF `{ft_rtf:.2f}`)",
    ]

    if compare_baseline:
        base_text, base_ms, _ = _run_whisper("baseline", audio)
        base_rtf = (base_ms / 1000.0) / duration_sec
        stats_parts.append(f"**Baseline:** `{base_ms:.0f} ms` (RTF `{base_rtf:.2f}`)")
    else:
        base_text = "Enable 'Compare with Pretrained Baseline' above to see side-by-side output."

    return ft_text or "(empty transcript)", base_text, "  •  ".join(stats_parts)


CUSTOM_CSS = """
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #0c4a6e 100%);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 18px;
    padding: 28px 32px;
    color: #f8fafc;
    margin-bottom: 16px;
}
.hero-badge {
    display: inline-block;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.16);
    color: #7dd3fc;
    border: 1px solid rgba(125, 211, 252, 0.35);
    margin-bottom: 10px;
}
.hero-title {
    font-size: 32px;
    font-weight: 800;
    line-height: 1.15;
    margin: 0 0 8px 0;
    color: #ffffff;
}
.hero-sub {
    font-size: 15px;
    color: #cbd5e1;
    margin: 0 0 14px 0;
    max-width: 760px;
}
.hero-links a {
    display: inline-block;
    margin-right: 10px;
    padding: 5px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    text-decoration: none;
    color: #e2e8f0;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.15);
}
.hero-links a:hover {
    background: rgba(255, 255, 255, 0.16);
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin: 4px 0 18px 0;
}
.kpi-box {
    background: #0f172a;
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 14px 16px;
}
.kpi-label {
    font-size: 12px;
    color: #94a3b8;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.kpi-val {
    font-size: 26px;
    font-weight: 800;
    color: #38bdf8;
    margin: 2px 0;
}
.kpi-note {
    font-size: 12px;
    color: #cbd5e1;
}
.output-hindi textarea {
    font-size: 18px !important;
    line-height: 1.6 !important;
}
.footer-note {
    text-align: center;
    font-size: 12.5px;
    color: #64748b;
    margin-top: 18px;
    padding-top: 12px;
    border-top: 1px solid rgba(148, 163, 184, 0.18);
}
"""

HERO_HTML = f"""
<div class="hero-card">
  <div class="hero-badge">Personal ML Project • Hindi Speech-to-Text</div>
  <h1 class="hero-title">🎙️ Hindi ASR Studio</h1>
  <p class="hero-sub">
    Speak in Hindi or upload an audio clip to transcribe Devanagari speech with my fine-tuned
    <strong>openai/whisper-small (LoRA r=32, α=64)</strong> model trained on Google FLEURS Hindi (<code>hi_in</code>),
    and compare it side-by-side against the pretrained baseline.
  </p>
  <div class="hero-links">
    <a href="https://huggingface.co/{FINETUNED_MODEL_ID}" target="_blank">🤗 Model Card</a>
    <a href="https://huggingface.co/datasets/google/fleurs" target="_blank">📊 Google FLEURS (hi_in)</a>
    <a href="https://huggingface.co/{BASE_MODEL_ID}" target="_blank">⚙️ Base: whisper-small</a>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-box">
    <div class="kpi-label">Test WER ↓</div>
    <div class="kpi-val">34.30%</div>
    <div class="kpi-note">Down from 69.59% (−50.7% rel.)</div>
  </div>
  <div class="kpi-box">
    <div class="kpi-label">Test CER ↓</div>
    <div class="kpi-val">12.63%</div>
    <div class="kpi-note">Down from 35.03% (−63.9% rel.)</div>
  </div>
  <div class="kpi-box">
    <div class="kpi-label">Inference RTF (T4)</div>
    <div class="kpi-val">0.1517</div>
    <div class="kpi-note">1.68s mean • ~6.6× real-time</div>
  </div>
  <div class="kpi-box">
    <div class="kpi-label">Win Rate (n=200)</div>
    <div class="kpi-val">94.0%</div>
    <div class="kpi-note">188 improved • Loops 20 → 1</div>
  </div>
</div>
"""

BENCHMARK_MD = """
### Evaluation Summary (`google/fleurs` `hi_in` | Held-out Test Set `n=200` | Tesla T4 FP16)

| Model | WER (%) ↓ | CER (%) ↓ | Mean Latency (ms) ↓ | P95 Latency (ms) ↓ | RTF ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pretrained Baseline (`openai/whisper-small`) | 69.59 | 35.03 | 1800.84 | 3247.12 | 0.1628 |
| **Fine-Tuned LoRA (`r=32`, `alpha=64`)** | **34.30** | **12.63** | **1678.04** | **2705.79** | **0.1517** |

**Training Setup & Highlights:**
- **Dataset:** 2,115 train clips (6.61 hrs; 5 clips >30s filtered), 239 validation clips, 200 test clips (16 kHz mono).
- **Unicode-safe Indic Normalization:** Preserves Devanagari vowel signs / matras (`M*` Unicode categories) so WER/CER stay accurate.
- **Convergence (3 epochs, 399 steps, ~49.6 min on T4):** Validation WER improved monotonically `44.49% → 39.44% → 36.80% → 36.37%`.
- **Example Fix (Test Clip #74, 5.82s):**
  - *Reference:* `चीज़ों पर कुछ बनाकर या खरोंच कर इस जगह को नुक़सान न पहुंचाएं`
  - *Baseline (576.9% WER):* repeated `"तो तो तो ..."` loop until truncation
  - *Fine-Tuned (30.8% WER):* `चीज़ों पर कुछ बना कर या खणोच कर इस जगह को नुखसान न पहुंचाएं`

**Limitations & Notes:**
- Trained primarily on read speech from Google FLEURS (`hi_in`); heavy background noise, overlapping speakers, or strong code-mixing may reduce accuracy.
- Clips longer than 30 seconds are automatically split into 30-second chunks.
"""

THEME = gr.themes.Soft(
    primary_hue="sky",
    secondary_hue="indigo",
    neutral_hue="slate",
)

GRADIO_MAJOR = int(gr.__version__.split(".")[0])
BLOCKS_KWARGS = {} if GRADIO_MAJOR >= 6 else {"theme": THEME, "css": CUSTOM_CSS}
LAUNCH_KWARGS = {"theme": THEME, "css": CUSTOM_CSS} if GRADIO_MAJOR >= 6 else {}

with gr.Blocks(title="Hindi ASR Studio", **BLOCKS_KWARGS) as demo:
    gr.HTML(HERO_HTML)

    with gr.Row():
        with gr.Column(scale=5):
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                format="wav",
                label="🎤 Record Hindi speech or upload audio (.wav, .mp3, .flac, .m4a, .ogg)",
            )
            gr.Markdown(
                "*Mic tip: If the microphone is blocked inside the embedded page, open the direct Space URL "
                "([bhatnagarbrand-hindi-asr-studio.hf.space](https://bhatnagarbrand-hindi-asr-studio.hf.space)) "
                "and allow microphone permission.*"
            )
            compare_toggle = gr.Checkbox(
                value=True,
                label="Compare side-by-side with Pretrained Baseline (openai/whisper-small)",
            )
            with gr.Row():
                transcribe_btn = gr.Button("Transcribe Audio", variant="primary", size="lg")
                clear_btn = gr.Button("Clear", variant="secondary", size="lg")

    stats_bar = gr.Markdown("Ready — record or upload a Hindi audio clip to start.")

    with gr.Row():
        ft_output = gr.Textbox(
            label="✨ Fine-Tuned Model — Bhatnagarbrand/whisper-small-fleurs-hi-lora",
            lines=4,
            placeholder="Your Devanagari transcription will appear here...",
            elem_classes=["output-hindi"],
        )
        base_output = gr.Textbox(
            label="⚙️ Pretrained Baseline — openai/whisper-small",
            lines=4,
            placeholder="Baseline output appears here when comparison is enabled...",
            elem_classes=["output-hindi"],
        )

    with gr.Accordion("📊 Benchmark Details, Training Setup & Error Analysis", open=False):
        gr.Markdown(BENCHMARK_MD)

    gr.HTML(
        '<div class="footer-note">'
        'Built as a personal ML project using PyTorch, Hugging Face Transformers, PEFT (LoRA), and Gradio.'
        '</div>'
    )

    transcribe_btn.click(
        fn=transcribe_audio,
        inputs=[audio_input, compare_toggle],
        outputs=[ft_output, base_output, stats_bar],
    )
    clear_btn.click(
        fn=lambda: (None, "", "", "Ready — record or upload a Hindi audio clip to start."),
        inputs=[],
        outputs=[audio_input, ft_output, base_output, stats_bar],
    )


if __name__ == "__main__":
    demo.launch(**LAUNCH_KWARGS)
