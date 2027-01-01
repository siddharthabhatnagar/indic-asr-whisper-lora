"""Evaluate baseline vs fine-tuned Whisper model on the exact same held-out test split.

Outputs:
  - eval_summary.json (WER, CER, mean/p95 latency, RTF, speedup/delta)
  - predictions_comparison.csv (side-by-side reference, baseline, fine-tuned, per-clip WER)
  - error_analysis.json (top improved clips and worst remaining failures)
  - results_report.md (ready-to-paste honest table + form summary snippet)
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import DEFAULT_DATASET, DEFAULT_MODEL_ID
from .data_utils import DATASET_PRESETS, decode_audio_16k, filter_and_summarize, load_raw_splits
from .text_utils import compute_corpus_error_rates, compute_sample_wer, normalize_asr_text


def _sync_if_cuda(device: str) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _transcribe_dataset(
    model,
    processor,
    dataset,
    language: str,
    device: str,
    max_new_tokens: int = 225,
    warmup_clips: int = 2,
) -> Tuple[List[str], Dict[str, float]]:
    import numpy as np
    import torch

    model.eval()
    model.config.use_cache = True
    predictions: List[str] = []
    latencies_ms: List[float] = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    # Warmup GPU kernels so first-clip JIT overhead does not skew latency
    for idx in range(min(warmup_clips, len(dataset))):
        sample = dataset[idx]
        arr, sr = decode_audio_16k(sample["audio"])
        feats = processor(
            arr,
            sampling_rate=sr,
            return_tensors="pt",
        ).input_features.to(device=device, dtype=model.dtype)
        with torch.inference_mode():
            _ = model.generate(
                feats,
                language=language,
                task="transcribe",
                max_new_tokens=max_new_tokens,
            )
    _sync_if_cuda(device)

    for sample in dataset:
        arr, sr = decode_audio_16k(sample["audio"])
        dur = float(sample["duration"])

        feats = processor(arr, sampling_rate=sr, return_tensors="pt").input_features.to(
            device=device, dtype=model.dtype
        )

        _sync_if_cuda(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred_ids = model.generate(
                feats,
                language=language,
                task="transcribe",
                max_new_tokens=max_new_tokens,
            )
        _sync_if_cuda(device)
        elapsed = time.perf_counter() - t0

        text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        predictions.append(text)
        latencies_ms.append(elapsed * 1000.0)
        total_audio_sec += dur
        total_infer_sec += elapsed

    refs = list(dataset["text"])
    wer_pct, cer_pct, n_eval = compute_corpus_error_rates(refs, predictions, normalize=True)
    lat_arr = np.array(latencies_ms, dtype=float) if latencies_ms else np.array([0.0])
    metrics = {
        "evaluated_samples": int(n_eval),
        "wer_percent": round(wer_pct, 2),
        "cer_percent": round(cer_pct, 2),
        "mean_latency_ms": round(float(lat_arr.mean()), 2),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "total_audio_sec": round(total_audio_sec, 2),
        "total_infer_sec": round(total_infer_sec, 2),
        "rtf": round(total_infer_sec / total_audio_sec, 4) if total_audio_sec > 0 else 0.0,
    }
    return predictions, metrics


def _load_finetuned_model(
    base_model_id: str,
    adapter_dir: Optional[str],
    merged_model_dir: Optional[str],
    torch_dtype,
    device: str,
):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if merged_model_dir:
        model = WhisperForConditionalGeneration.from_pretrained(
            merged_model_dir, torch_dtype=torch_dtype
        ).to(device)
        processor = WhisperProcessor.from_pretrained(merged_model_dir)
        return model, processor, merged_model_dir

    if adapter_dir:
        from peft import PeftModel

        base = WhisperForConditionalGeneration.from_pretrained(
            base_model_id, torch_dtype=torch_dtype
        )
        peft_model = PeftModel.from_pretrained(base, adapter_dir)
        model = peft_model.merge_and_unload().to(device)
        processor = WhisperProcessor.from_pretrained(adapter_dir)
        return model, processor, adapter_dir

    raise ValueError("Provide either --adapter_dir or --merged_model_dir.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs fine-tuned Whisper.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASET_PRESETS.keys()))
    parser.add_argument("--base_model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter_dir", default=None)
    parser.add_argument("--merged_model_dir", default=None)
    parser.add_argument("--output_dir", default="outputs/eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=225)
    parser.add_argument("--no_fp16", action="store_true")
    return parser.parse_args()


def main() -> None:
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if (device == "cuda" and not args.no_fp16) else torch.float32

    raw_splits, preset = load_raw_splits(
        args.dataset,
        seed=args.seed,
        max_test_samples=args.max_test_samples,
        only_test=True,
    )
    clean_splits, _ = filter_and_summarize(raw_splits, str(out_dir / "eda_test"), preset)
    test_ds = clean_splits["test"]
    print(f"[INFO] Evaluating on {len(test_ds)} test clips ({preset.display_name}) using {device}")

    # 1. Baseline model evaluation
    print(f"[INFO] Running baseline: {args.base_model_id}")
    base_model = WhisperForConditionalGeneration.from_pretrained(
        args.base_model_id, torch_dtype=torch_dtype
    ).to(device)
    base_proc = WhisperProcessor.from_pretrained(
        args.base_model_id, language=preset.whisper_language, task="transcribe"
    )
    base_preds, base_metrics = _transcribe_dataset(
        base_model, base_proc, test_ds, preset.whisper_language, device, args.max_new_tokens
    )
    del base_model
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. Fine-tuned model evaluation
    print("[INFO] Running fine-tuned model...")
    ft_model, ft_proc, ft_source = _load_finetuned_model(
        args.base_model_id, args.adapter_dir, args.merged_model_dir, torch_dtype, device
    )
    ft_preds, ft_metrics = _transcribe_dataset(
        ft_model, ft_proc, test_ds, preset.whisper_language, device, args.max_new_tokens
    )

    wer_abs_drop = round(base_metrics["wer_percent"] - ft_metrics["wer_percent"], 2)
    wer_rel_drop = (
        round(100.0 * wer_abs_drop / base_metrics["wer_percent"], 1)
        if base_metrics["wer_percent"] > 0
        else 0.0
    )

    summary = {
        "dataset": preset.key,
        "display_name": preset.display_name,
        "language": preset.whisper_language,
        "base_model_id": args.base_model_id,
        "finetuned_source": ft_source,
        "device": device,
        "dtype": str(torch_dtype),
        "baseline": base_metrics,
        "finetuned": ft_metrics,
        "wer_absolute_improvement_pct_pts": wer_abs_drop,
        "wer_relative_reduction_pct": wer_rel_drop,
    }
    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 3. Side-by-side predictions & error analysis
    rows: List[Dict[str, Any]] = []
    for idx, (sample, b_pred, f_pred) in enumerate(zip(test_ds, base_preds, ft_preds)):
        ref = sample["text"]
        b_wer = compute_sample_wer(ref, b_pred)
        f_wer = compute_sample_wer(ref, f_pred)
        rows.append(
            {
                "index": idx,
                "duration_sec": round(float(sample["duration"]), 2),
                "speaker_id": sample["speaker_id"],
                "reference": ref,
                "reference_norm": normalize_asr_text(ref),
                "baseline_pred": b_pred,
                "finetuned_pred": f_pred,
                "baseline_wer_pct": round(b_wer, 1),
                "finetuned_wer_pct": round(f_wer, 1),
                "delta_wer_pct": round(b_wer - f_wer, 1),
            }
        )

    csv_path = out_dir / "predictions_comparison.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    top_improved = sorted(rows, key=lambda r: r["delta_wer_pct"], reverse=True)[:5]
    worst_remaining = sorted(rows, key=lambda r: r["finetuned_wer_pct"], reverse=True)[:5]
    with open(out_dir / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(
            {"top_improved": top_improved, "worst_remaining": worst_remaining},
            f,
            indent=2,
            ensure_ascii=False,
        )

    report = f"""# Evaluation Report — {preset.display_name}

Device: `{device}` (`{torch_dtype}`) | Test clips: `{base_metrics['evaluated_samples']}`

| Model | WER (%) ↓ | CER (%) ↓ | Mean Latency (ms) ↓ | P95 Latency (ms) ↓ | RTF ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`{args.base_model_id}`) | {base_metrics['wer_percent']} | {base_metrics['cer_percent']} | {base_metrics['mean_latency_ms']} | {base_metrics['p95_latency_ms']} | {base_metrics['rtf']} |
| Fine-tuned (LoRA) | {ft_metrics['wer_percent']} | {ft_metrics['cer_percent']} | {ft_metrics['mean_latency_ms']} | {ft_metrics['p95_latency_ms']} | {ft_metrics['rtf']} |

- **WER change:** {wer_abs_drop:+.2f} percentage points ({wer_rel_drop:+.1f}% relative reduction)
- **CER change:** {base_metrics['cer_percent'] - ft_metrics['cer_percent']:+.2f} percentage points

## Copy-Paste Application Form Summary
I fine-tuned `{args.base_model_id}` using LoRA (`peft`, FP16 AMP) on {preset.display_name} ({base_metrics['evaluated_samples']} held-out test clips evaluated after EDA and filtering to 16 kHz <=30s). On the test split, WER moved from {base_metrics['wer_percent']}% to {ft_metrics['wer_percent']}% ({wer_rel_drop:+.1f}% relative) and CER from {base_metrics['cer_percent']}% to {ft_metrics['cer_percent']}%, with {ft_metrics['mean_latency_ms']} ms mean latency (RTF {ft_metrics['rtf']}) on `{device}`.
"""
    (out_dir / "results_report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"[INFO] Saved artifacts to {out_dir}")


if __name__ == "__main__":
    main()
