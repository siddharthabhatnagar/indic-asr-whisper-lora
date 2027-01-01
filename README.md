# Hindi ASR Studio — Whisper LoRA + Web Demo + FastAPI

Personal end-to-end Automatic Speech Recognition (ASR) project:
- **Live Web Demo:** [`huggingface.co/spaces/Bhatnagarbrand/hindi-asr-studio`](https://huggingface.co/spaces/Bhatnagarbrand/hindi-asr-studio) (direct: [`bhatnagarbrand-hindi-asr-studio.hf.space`](https://bhatnagarbrand-hindi-asr-studio.hf.space))
- **Published Model:** [`Bhatnagarbrand/whisper-small-fleurs-hi-lora`](https://huggingface.co/Bhatnagarbrand/whisper-small-fleurs-hi-lora) on Hugging Face Hub (`484 MB` safetensors).
- **Source Code:** [`github.com/siddharthabhatnagar/indic-asr-whisper-lora`](https://github.com/siddharthabhatnagar/indic-asr-whisper-lora)
- **Web App (`hf_space/`):** Interactive **Gradio** studio (`microphone` + `audio upload` + side-by-side baseline comparison + latency/RTF metrics + auto 30s chunking).
- Fine-tuned `openai/whisper-small` with **LoRA (`peft`, `r=32`, `alpha=64`)** in FP16 AMP on **Google FLEURS Hindi (`hi_in`)** using a **Tesla T4 GPU** (49.6 min, 3 epochs).
- Built **Unicode-safe Indic text normalization** (preserves Devanagari & Gujarati combining marks/matras in `M*` Unicode categories so WER/CER stay accurate).
- Supports **`google/fleurs` (`hi_in`, `gu_in`)** via `refs/convert/parquet` and **`ai4bharat/Svarah`** with **speaker-disjoint 80/10/10 splitting** (zero speaker leakage).
- Evaluated **pretrained baseline vs fine-tuned model** apples-to-apples on the same held-out test set (`n=200`) with GPU warmup and `torch.cuda.synchronize()` latency timing.
- Includes a **FastAPI `/transcribe` inference API** supporting both PyTorch (`hf`) and CTranslate2 (`ct2`) backends.

## Key Results (`google/fleurs` `hi_in` | Tesla T4 FP16)

| Model | Test Clips | WER (%) ↓ | CER (%) ↓ | Mean Latency (ms) ↓ | P95 Latency (ms) ↓ | RTF ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`openai/whisper-small`) | 200 | 69.59 | 35.03 | 1800.84 | 3247.12 | 0.1628 |
| **Fine-tuned (LoRA `r=32`, `alpha=64`)** | **200** | **34.30** | **12.63** | **1678.04** | **2705.79** | **0.1517** |

- **WER reduction:** **−35.29 percentage points (50.7% relative reduction)**
- **CER reduction:** **−22.40 percentage points (63.9% relative reduction)**
- **Latency improvement:** **−122.80 ms mean**, **−541.33 ms P95** (eliminated baseline repetition loops)
- **Win rate:** **188 / 200 test clips improved (94.0%)**, 5 tied, 7 regressed
- **Repetition/hallucination loops (`WER > 100%`):** **20 / 200 (10.0%) → 1 / 200 (0.5%)**

> *Note on CTranslate2:* Model conversion (`479/479` weights to `ct2_int8`) succeeded cleanly. GPU benchmarking in Colab was blocked by a Colab CUDA 13 vs `ctranslate2` `libcublas.so.12` mismatch, so the table above reports apples-to-apples PyTorch FP16 numbers on Tesla T4.

## Dataset & EDA

Loaded from `google/fleurs` (`data_dir="hi_in"`, `revision="refs/convert/parquet"`), using the official `train`/`validation`/`test` splits (note: the FLEURS Parquet branch omits `speaker_id`, so official splits were kept as-is). Audio was decoded lazily with `soundfile`/`librosa` at **16 kHz mono** and filtered to **`0.2s–30.0s`** with non-empty normalized transcripts.

| Split | Before | After | Dropped | Total Hours | Mean Duration (s) | P95 Duration (s) | Mean Words |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 2120 | 2115 | 5 (>30s) | 6.611 | 11.25 | 18.66 | 24.22 |
| Validation | 239 | 239 | 0 | 0.713 | 10.73 | 18.61 | 22.63 |
| Test (evaluated subset) | 200 | 200 | 0 | 0.615 | 11.06 | 18.30 | 24.05 |

![Audio Duration and Transcript Word Count Distributions](assets/eda_distributions.png)

## Training Progression (3 Epochs, 399 Steps, 2977.7 s on T4)

| Step | Epoch | Eval Loss | Val WER (%) ↓ | Val CER (%) ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 0.75 | 0.5329 | 44.49 | 17.58 |
| 200 | 1.51 | 0.3884 | 39.44 | 15.40 |
| 300 | 2.26 | 0.3565 | 36.80 | 13.89 |
| **399** | **3.00** | **0.3486** | **36.37** | **13.87** |

Average train loss across run: `0.8881` (step 25: `2.23` → step 375: `0.58`). Both loss and validation WER improved monotonically with no overfitting.

![Training Loss and Validation WER Curves](assets/training_curves.png)

## Error Analysis (Real Test Examples)

Full side-by-side predictions live in [`results_summary/predictions_comparison.csv`](results_summary/predictions_comparison.csv).

**Why WER dropped so sharply — eliminating baseline repetition loops:**
- **Clip #74 (5.82s):**
  - *Reference:* `चीज़ों पर कुछ बनाकर या खरोंच कर इस जगह को नुक़सान न पहुंचाएं`
  - *Baseline (576.9% WER):* `"तो तो तो ..."` (repeated until `max_new_tokens=225`)
  - *Fine-tuned (30.8% WER):* `चीज़ों पर कुछ बना कर या खणोच कर इस जगह को नुखसान न पहुंचाएं`
- **Clip #93 (8.16s):**
  - *Reference:* `इस प्रकार जब पेंसिल आई तो यह कई लोगों के लिए एक अच्छी दोस्त थी`
  - *Baseline (293.3% WER):* repeated phrase loops until truncation
  - *Fine-tuned (13.3% WER):* `इस प्रकार जब पेंसिल आई तो यह कई लोगों के लिए कच्छी दोस्त थी`

**What still causes remaining errors:**
- **Fast/unclear speech with rare words:** e.g., Clip #32 (`4.08s`, `राजनीतिक बकवास और मूर्खतापूर्ण`) stayed at `125.0%` WER for both baseline and fine-tuned models.
- **Speaker/accent sensitivity:** Clip #94 (same sentence as Clip #74 spoken differently) regressed slightly (`76.9% → 84.6%` WER).
- **Nukta & compound-word spacing:** differences like `बनाकर` vs `बना कर` and `नुक़सान` vs `नुखसान` penalize WER even when readable — reflected in the much lower **12.63% CER**.

**Next improvements:** train longer / on larger multi-speaker Hindi corpora (`AI4Bharat IndicVoices` / `Kathbath`), add SpecAugment/speed perturbation, and run GPU-side `CTranslate2` (`int8`/`fp16`) benchmarking in a CUDA 12 environment.

## Architecture

```text
google/fleurs (hi_in, refs/convert/parquet)
   │
   ▼  EDA (Pandas/Matplotlib) + soundfile/librosa 16 kHz + [0.2s–30s] filter
Clean Splits  ──►  Pretrained Whisper-Small Baseline (69.59% WER | 1801 ms | RTF 0.1628)
   │
   ▼  LoRA Fine-Tuning (PEFT r=32, alpha=64, FP32 master + FP16 AMP, Tesla T4)
Best Checkpoint (36.37% Val WER @ step 399)
   │
   ├──► Held-out Test Eval (34.30% WER | 12.63% CER | 1678 ms | RTF 0.1517)
   ├──► Side-by-Side Error Analysis (CSV + JSON + Report)
   ├──► CTranslate2 int8 Export (ct2-transformers-converter)
   └──► FastAPI Serving (`POST /transcribe`)
```

## Project Structure

```text
├── assets/
│   ├── eda_distributions.png                # Audio duration & word-count histograms
│   └── training_curves.png                  # Loss & validation WER progression
├── hf_space/                                # Deploy-ready Gradio website (Hugging Face Spaces / local)
│   ├── app.py
│   ├── README.md
│   └── requirements.txt
├── notebooks/
│   └── Indic_ASR_Whisper_LoRA_Colab.ipynb   # Standalone Google Colab / Kaggle T4 notebook
├── results_summary/                         # Actual outputs from the Tesla T4 run
│   ├── eda_summary.json
│   ├── eval_summary.json
│   ├── predictions_comparison.csv
│   ├── results_report.md
│   └── training_log_history.json
├── src/
│   ├── config.py          # Dataset presets (fleurs_hi, fleurs_gu, svarah)
│   ├── text_utils.py      # Unicode-safe Indic normalization + Levenshtein WER/CER
│   ├── data_utils.py      # Loading (decode=False), speaker-disjoint split, filtering, EDA
│   ├── train.py           # LoRA fine-tuning, curve plotting, merging, optional HF push
│   ├── evaluate.py        # Baseline vs fine-tuned evaluation + error analysis
│   ├── benchmark_ct2.py   # Optional CTranslate2 / faster-whisper quantization benchmark
│   └── app.py             # FastAPI inference API (/health, /transcribe)
├── tests/
│   └── test_utils.py      # Zero-dependency unit tests
└── requirements.txt
```

## Quick Start

### Launch the Web App (`hf_space/app.py`)
Deploy `hf_space/` directly to a new **Hugging Face Space** (`Gradio` SDK) or run locally:
```bash
pip install -r hf_space/requirements.txt
python hf_space/app.py
```

### Run on Free Google Colab T4
1. Upload [`notebooks/Indic_ASR_Whisper_LoRA_Colab.ipynb`](notebooks/Indic_ASR_Whisper_LoRA_Colab.ipynb) to Google Colab.
2. Select **`Runtime → Change runtime type → T4 GPU`**.
3. Choose `DATASET` (`"fleurs_hi"`, `"fleurs_gu"`, or `"svarah"`) in Cell 2 and run all cells.

### Run Locally / CLI
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m src.data_utils --dataset fleurs_hi --output_dir outputs/eda
python -m src.train --dataset fleurs_hi --model_id openai/whisper-small \
  --batch_size 8 --grad_accum 2 --num_epochs 3 --merge_and_save \
  --output_dir outputs/whisper_lora_run
python -m src.evaluate --dataset fleurs_hi --base_model_id openai/whisper-small \
  --merged_model_dir outputs/whisper_lora_run/merged_model --output_dir outputs/eval

# Serve FastAPI endpoint
ASR_BACKEND=hf ASR_MODEL_PATH=outputs/whisper_lora_run/merged_model ASR_LANGUAGE=hindi \
  uvicorn src.app:app --host 0.0.0.0 --port 8000
```

### Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

## Key Engineering Decisions
- **Indic matra preservation:** Standard regex stripping (`[^\w\s]`) deletes Devanagari/Gujarati vowel signs (`Mn`/`Mc` Unicode categories). `src/text_utils.py` preserves `L*`, `M*`, and `N*` categories after NFC normalization while stripping danda (`।`/`॥`), punctuation, and zero-width chars.
- **Cross-version `datasets` & `transformers` compatibility:** Uses `Audio(decode=False)` + `soundfile`/`librosa` (avoiding `torchcodec`/FFmpeg breaks in `datasets>=4.0`) and computed integer `warmup_steps` (avoiding removed `warmup_ratio` in `transformers>=5.0`).
- **AMP stability with LoRA:** Base Whisper weights load in `float32` while `fp16=True` runs AMP autocast, avoiding `ValueError: Attempting to unscale FP16 gradients`. `model.enable_input_require_grads()` is called prior to `get_peft_model()` for gradient checkpointing.
- **Accurate GPU latency:** Evaluation warms up CUDA kernels on 2 clips and synchronizes with `torch.cuda.synchronize()`.
