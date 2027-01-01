"""Optional CTranslate2 (faster-whisper) conversion & fp16/int8 latency benchmark.

Requires:
    pip install ctranslate2 faster-whisper
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

from .config import DEFAULT_DATASET
from .data_utils import DATASET_PRESETS, decode_audio_16k, filter_and_summarize, load_raw_splits
from .text_utils import compute_corpus_error_rates


def _ensure_copy_files(merged_model_dir: str, base_model_id: str) -> None:
    """Ensure tokenizer.json and preprocessor_config.json exist for ct2-transformers-converter."""
    import shutil
    from huggingface_hub import hf_hub_download

    target_dir = Path(merged_model_dir)
    for fname in ("tokenizer.json", "preprocessor_config.json"):
        dest = target_dir / fname
        if not dest.exists():
            print(f"[INFO] {fname} missing in {target_dir}; fetching from {base_model_id}...")
            cached = hf_hub_download(repo_id=base_model_id, filename=fname)
            shutil.copy2(cached, dest)


def _convert_to_ct2(merged_model_dir: str, ct2_out_dir: str, quantization: str, base_model_id: str) -> None:
    _ensure_copy_files(merged_model_dir, base_model_id)
    cmd = [
        "ct2-transformers-converter",
        "--model",
        merged_model_dir,
        "--output_dir",
        ct2_out_dir,
        "--copy_files",
        "tokenizer.json",
        "preprocessor_config.json",
        "--quantization",
        quantization,
        "--force",
    ]
    print("[INFO] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and benchmark merged Whisper with CTranslate2.")
    parser.add_argument("--merged_model_dir", required=True)
    parser.add_argument("--base_model_id", default="openai/whisper-small")
    parser.add_argument("--ct2_output_dir", default="outputs/ct2_model")
    parser.add_argument("--quantization", default="int8", choices=["float16", "int8", "int8_float16", "float32"])
    parser.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASET_PRESETS.keys()))
    parser.add_argument("--max_test_samples", type=int, default=100)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SystemExit(
            "faster-whisper / ctranslate2 not installed. Run: pip install ctranslate2 faster-whisper"
        ) from exc

    import numpy as np

    args = parse_args()
    out_dir = Path(args.ct2_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _convert_to_ct2(args.merged_model_dir, str(out_dir), args.quantization, args.base_model_id)

    raw_splits, preset = load_raw_splits(
        args.dataset, seed=args.seed, max_test_samples=args.max_test_samples
    )
    clean_splits, _ = filter_and_summarize(raw_splits, str(out_dir / "eda_bench"), preset)
    test_ds = clean_splits["test"]

    # Map full language name to ISO code for faster-whisper
    lang_map = {"hindi": "hi", "gujarati": "gu", "english": "en"}
    iso_lang = lang_map.get(preset.whisper_language, None)

    model = WhisperModel(str(out_dir), device=args.device, compute_type=args.quantization)

    # Warmup first sample
    if len(test_ds) > 0:
        w_arr, _ = decode_audio_16k(test_ds[0]["audio"])
        _ = list(model.transcribe(w_arr, language=iso_lang)[0])

    preds = []
    latencies_ms = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    for sample in test_ds:
        arr, _ = decode_audio_16k(sample["audio"])
        t0 = time.perf_counter()
        segments, _ = model.transcribe(arr, language=iso_lang, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        elapsed = time.perf_counter() - t0
        preds.append(text)
        latencies_ms.append(elapsed * 1000.0)
        total_audio_sec += float(sample["duration"])
        total_infer_sec += elapsed

    wer_pct, cer_pct, n_eval = compute_corpus_error_rates(list(test_ds["text"]), preds, normalize=True)
    lat_arr = np.array(latencies_ms, dtype=float) if latencies_ms else np.array([0.0])

    result = {
        "backend": "faster-whisper / CTranslate2",
        "device": args.device,
        "quantization": args.quantization,
        "evaluated_samples": int(n_eval),
        "wer_percent": round(wer_pct, 2),
        "cer_percent": round(cer_pct, 2),
        "mean_latency_ms": round(float(lat_arr.mean()), 2),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "rtf": round(total_infer_sec / total_audio_sec, 4) if total_audio_sec > 0 else 0.0,
    }
    with open(out_dir / "ct2_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
