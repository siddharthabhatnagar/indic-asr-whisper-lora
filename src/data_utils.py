"""Dataset loading, speaker-disjoint splitting, filtering, and EDA utilities."""

import io
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import (
    DATASET_PRESETS,
    DatasetPreset,
    MAX_DURATION_SEC,
    MIN_DURATION_SEC,
    TARGET_SAMPLE_RATE,
)
from .text_utils import normalize_asr_text


def decode_audio_16k(audio_obj: Dict[str, Any], target_sr: int = TARGET_SAMPLE_RATE):
    """Decode HF Audio dict safely across datasets 2.x/3.x/4.x without torchcodec.

    Works with `Audio(decode=False)` dicts containing `bytes` or `path`, as well as
    already-decoded dicts containing `array` + `sampling_rate`.
    Returns `(np.ndarray float32 mono, sample_rate)`.
    """
    import numpy as np

    if "array" in audio_obj and audio_obj["array"] is not None:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj.get("sampling_rate", target_sr))
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        if sr != target_sr and len(arr) > 0:
            import librosa

            arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return np.asarray(arr, dtype=np.float32), sr

    import soundfile as sf

    raw_bytes = audio_obj.get("bytes")
    path = audio_obj.get("path")
    arr = None
    sr = target_sr

    if raw_bytes is not None:
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        except Exception:
            import librosa

            arr, sr = librosa.load(io.BytesIO(raw_bytes), sr=target_sr, mono=True)
    elif path:
        try:
            arr, sr = sf.read(path, dtype="float32", always_2d=False)
        except Exception:
            import librosa

            arr, sr = librosa.load(path, sr=target_sr, mono=True)
    else:
        return np.zeros((0,), dtype=np.float32), target_sr

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if sr != target_sr and len(arr) > 0:
        import librosa

        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return np.asarray(arr, dtype=np.float32), int(sr)


def assign_speaker_splits(
    speaker_ids: Sequence[Any],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Split row indices into train/validation/test with ZERO speaker overlap.

    Pure-Python helper so it is easy to inspect and unit test without heavy ML imports.
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0):
        raise ValueError("Invalid split ratios.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0.")

    speaker_to_indices: Dict[str, List[int]] = {}
    for idx, spk in enumerate(speaker_ids):
        key = str(spk) if spk is not None else f"__unknown_{idx}"
        speaker_to_indices.setdefault(key, []).append(idx)

    speakers = sorted(speaker_to_indices.keys())
    if len(speakers) < 3:
        raise ValueError(
            f"Need at least 3 distinct speakers for speaker-disjoint split, got {len(speakers)}."
        )

    rng = random.Random(seed)
    rng.shuffle(speakers)

    n_total = len(speakers)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio))) if val_ratio > 0 else 0
    if n_train + n_val >= n_total:
        n_val = max(1, n_total - n_train - 1) if val_ratio > 0 else 0
        n_train = n_total - n_val - 1

    train_spk = set(speakers[:n_train])
    val_spk = set(speakers[n_train : n_train + n_val])
    test_spk = set(speakers[n_train + n_val :])

    splits: Dict[str, List[int]] = {"train": [], "validation": [], "test": []}
    for spk in train_spk:
        splits["train"].extend(speaker_to_indices[spk])
    for spk in val_spk:
        splits["validation"].extend(speaker_to_indices[spk])
    for spk in test_spk:
        splits["test"].extend(speaker_to_indices[spk])

    for split_name in splits:
        splits[split_name].sort()

    return splits


def detect_text_column(column_names: Sequence[str], preset: DatasetPreset) -> str:
    """Resolve the transcript column name cleanly across supported datasets."""
    for col in preset.preferred_text_cols:
        if col in column_names:
            return col
    raise KeyError(
        f"Could not find any transcript column {preset.preferred_text_cols} in {list(column_names)}"
    )


def get_preset(dataset_key: str) -> DatasetPreset:
    if dataset_key not in DATASET_PRESETS:
        valid = ", ".join(sorted(DATASET_PRESETS.keys()))
        raise ValueError(f"Unknown dataset '{dataset_key}'. Choose one of: {valid}")
    return DATASET_PRESETS[dataset_key]


def load_raw_splits(
    dataset_key: str,
    seed: int = 42,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    only_test: bool = False,
):
    """Load dataset splits as a Hugging Face DatasetDict with standardized columns:
    `audio` (16 kHz), `text` (str), `duration` (float), `speaker_id` (str).
    """
    from datasets import Audio, DatasetDict, load_dataset

    preset = get_preset(dataset_key)

    load_kwargs: Dict[str, Any] = {}
    if preset.hf_revision:
        load_kwargs["revision"] = preset.hf_revision

    if preset.hf_config:
        # On auto-converted parquet branches (`refs/convert/parquet`), language subsets live
        # under subdirectories (`data_dir`), with only a single 'default' BuilderConfig.
        if preset.hf_revision == "refs/convert/parquet":
            raw = load_dataset(preset.hf_name, data_dir=preset.hf_config, **load_kwargs)
        else:
            raw = load_dataset(preset.hf_name, preset.hf_config, **load_kwargs)
    else:
        raw = load_dataset(preset.hf_name, **load_kwargs)

    if not isinstance(raw, DatasetDict):
        raw = DatasetDict({"test": raw})

    if preset.is_speaker_split:
        base_split_name = "test" if "test" in raw else list(raw.keys())[0]
        full_ds = raw[base_split_name]
        if preset.speaker_col and preset.speaker_col in full_ds.column_names:
            spk_ids = full_ds[preset.speaker_col]
            idx_map = assign_speaker_splits(spk_ids, train_ratio=0.8, val_ratio=0.1, seed=seed)
            ds_dict = DatasetDict(
                {
                    "train": full_ds.select(idx_map["train"]),
                    "validation": full_ds.select(idx_map["validation"]),
                    "test": full_ds.select(idx_map["test"]),
                }
            )
        else:
            # Fallback random split if dataset revision lacks speaker metadata
            split1 = full_ds.train_test_split(test_size=0.2, seed=seed)
            split2 = split1["test"].train_test_split(test_size=0.5, seed=seed)
            ds_dict = DatasetDict(
                {
                    "train": split1["train"],
                    "validation": split2["train"],
                    "test": split2["test"],
                }
            )
    else:
        # Use official train / validation / test splits when available
        ds_dict = DatasetDict(
            {
                "train": raw["train"],
                "validation": raw["validation"] if "validation" in raw else raw["test"],
                "test": raw["test"] if "test" in raw else raw["validation"],
            }
        )

    if only_test:
        ds_dict = DatasetDict({"test": ds_dict["test"]})

    caps = {
        "train": max_train_samples,
        "validation": max_val_samples,
        "test": max_test_samples,
    }

    standardized = {}
    for split_name, ds in ds_dict.items():
        if caps[split_name] is not None and caps[split_name] < len(ds):
            ds = ds.shuffle(seed=seed).select(range(caps[split_name]))

        text_col = detect_text_column(ds.column_names, preset)
        # decode=False avoids torchcodec/FFmpeg issues in datasets>=4.0; soundfile decodes lazily
        ds = ds.cast_column("audio", Audio(decode=False))

        def _standardize(example: Dict[str, Any]) -> Dict[str, Any]:
            arr, sr = decode_audio_16k(example["audio"], TARGET_SAMPLE_RATE)
            dur = float(len(arr)) / float(sr) if sr else 0.0
            spk = example.get(preset.speaker_col, "unknown") if preset.speaker_col else "unknown"
            return {
                "text": str(example.get(text_col) or "").strip(),
                "duration": dur,
                "speaker_id": str(spk),
            }

        ds = ds.map(_standardize, desc=f"Standardizing {split_name}")

        keep_cols = {"audio", "text", "duration", "speaker_id"}
        drop_cols = [c for c in ds.column_names if c not in keep_cols]
        if drop_cols:
            ds = ds.remove_columns(drop_cols)

        standardized[split_name] = ds

    return DatasetDict(standardized), preset


def filter_and_summarize(ds_dict, output_dir: str, preset: DatasetPreset):
    """Run EDA with Pandas/Matplotlib, save charts + JSON report, and filter bad clips."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from datasets import DatasetDict

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows_before: List[Dict[str, Any]] = []
    filtered_splits = {}
    stats: Dict[str, Any] = {
        "dataset": preset.key,
        "display_name": preset.display_name,
        "whisper_language": preset.whisper_language,
        "speaker_disjoint_split": preset.is_speaker_split,
        "splits": {},
    }

    for split_name, ds in ds_dict.items():
        n_before = len(ds)
        durations = ds["duration"]
        texts = ds["text"]
        speakers = ds["speaker_id"]

        for dur, txt, spk in zip(durations, texts, speakers):
            norm_txt = normalize_asr_text(txt)
            rows_before.append(
                {
                    "split": split_name,
                    "duration": float(dur),
                    "word_count": len(norm_txt.split()) if norm_txt else 0,
                    "char_count": len(norm_txt),
                    "speaker_id": spk,
                }
            )

        def _is_valid(example: Dict[str, Any]) -> bool:
            dur = example["duration"]
            norm = normalize_asr_text(example["text"])
            return MIN_DURATION_SEC <= dur <= MAX_DURATION_SEC and len(norm) > 0

        clean_ds = ds.filter(_is_valid, desc=f"Filtering {split_name}")
        filtered_splits[split_name] = clean_ds

        clean_durs = np.array(clean_ds["duration"], dtype=float)
        clean_words = np.array(
            [len(normalize_asr_text(t).split()) for t in clean_ds["text"]], dtype=int
        )
        unique_speakers = len(set(clean_ds["speaker_id"]))

        stats["splits"][split_name] = {
            "samples_before": int(n_before),
            "samples_after": int(len(clean_ds)),
            "dropped_samples": int(n_before - len(clean_ds)),
            "total_hours": round(float(clean_durs.sum() / 3600.0), 3) if len(clean_durs) else 0.0,
            "mean_duration_sec": round(float(clean_durs.mean()), 2) if len(clean_durs) else 0.0,
            "p95_duration_sec": round(float(np.percentile(clean_durs, 95)), 2) if len(clean_durs) else 0.0,
            "mean_words": round(float(clean_words.mean()), 2) if len(clean_words) else 0.0,
            "unique_speakers": int(unique_speakers),
        }

    # Check speaker overlap across splits if speaker metadata is populated
    split_spk_sets = {
        k: set(v["speaker_id"]) - {"unknown", "None"} for k, v in filtered_splits.items()
    }
    stats["speaker_overlap"] = {
        "train_val": len(split_spk_sets.get("train", set()) & split_spk_sets.get("validation", set())),
        "train_test": len(split_spk_sets.get("train", set()) & split_spk_sets.get("test", set())),
        "val_test": len(split_spk_sets.get("validation", set()) & split_spk_sets.get("test", set())),
    }

    df = pd.DataFrame(rows_before)
    df.to_csv(out_path / "eda_raw_metadata.csv", index=False)

    # Plot 1: Audio duration distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for split_name, grp in df.groupby("split"):
        ax.hist(grp["duration"], bins=30, alpha=0.55, label=f"{split_name} (n={len(grp)})")
    ax.axvline(MAX_DURATION_SEC, color="red", linestyle="--", linewidth=1.2, label="30s Whisper window")
    ax.set_title(f"{preset.display_name} — Audio Duration Distribution")
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Clip count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "duration_hist.png", dpi=150)
    plt.close(fig)

    # Plot 2: Transcript word count distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for split_name, grp in df.groupby("split"):
        ax.hist(grp["word_count"], bins=25, alpha=0.55, label=f"{split_name} (n={len(grp)})")
    ax.set_title(f"{preset.display_name} — Transcript Word Count Distribution")
    ax.set_xlabel("Normalized words per utterance")
    ax.set_ylabel("Clip count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "word_count_hist.png", dpi=150)
    plt.close(fig)

    with open(out_path / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    return DatasetDict(filtered_splits), stats


def run_eda_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run dataset EDA & generate charts.")
    parser.add_argument("--dataset", default="fleurs_hi", choices=sorted(DATASET_PRESETS.keys()))
    parser.add_argument("--output_dir", default="outputs/eda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_splits, preset = load_raw_splits(args.dataset, seed=args.seed)
    _, stats = filter_and_summarize(raw_splits, args.output_dir, preset)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_eda_cli()
