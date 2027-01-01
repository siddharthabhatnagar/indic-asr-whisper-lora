---
title: Hindi ASR Studio
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "6.0.0"
app_file: app.py
models:
  - Bhatnagarbrand/whisper-small-fleurs-hi-lora
pinned: false
---

# Hindi ASR Studio

Personal machine learning project — an interactive Hindi speech-to-text web app powered by **`Bhatnagarbrand/whisper-small-fleurs-hi-lora`**, a LoRA fine-tuned `openai/whisper-small` model trained on **Google FLEURS Hindi (`hi_in`)**.

## Highlights
- **Live Microphone & Audio Upload** (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, auto-chunked for clips longer than 30s).
- **Side-by-Side Comparison** against the pretrained `openai/whisper-small` baseline with live latency (ms) and RTF metrics.
- **Verified Held-Out Test Results (`n=200`, Tesla T4 FP16):**
  - WER: **69.59% → 34.30%** (−50.7% relative)
  - CER: **35.03% → 12.63%** (−63.9% relative)
  - Mean Latency: **1800.84 ms → 1678.04 ms** (RTF `0.1517`)
  - Baseline repetition/hallucination loops (`WER > 100%`): **20/200 → 1/200**
  - Improved clips: **188 / 200 (94.0%)**

## Model
- Fine-tuned model: [`Bhatnagarbrand/whisper-small-fleurs-hi-lora`](https://huggingface.co/Bhatnagarbrand/whisper-small-fleurs-hi-lora)
- Base model: [`openai/whisper-small`](https://huggingface.co/openai/whisper-small)
- Dataset: [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (`hi_in`)
