"""Fine-tune Whisper with LoRA on Hindi (FLEURS), Gujarati (FLEURS), or Indian English (Svarah).

Designed to run reliably on:
  - Free Google Colab / Kaggle T4 GPU (16 GB VRAM): default batch_size=8, grad_accum=2
  - Local GTX 1650 (4 GB VRAM): --model_id openai/whisper-small --batch_size 1 --grad_accum 16
    (or --model_id openai/whisper-base for faster iteration)
"""

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Union

from .config import DEFAULT_DATASET, DEFAULT_MODEL_ID, MAX_LABEL_LENGTH
from .data_utils import DATASET_PRESETS, decode_audio_16k, filter_and_summarize, load_raw_splits
from .text_utils import compute_corpus_error_rates


@dataclasses.dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pad mel-spectrogram inputs and label token sequences for Whisper Seq2Seq training."""

    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], Any]]]
    ) -> Dict[str, Any]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )

        # Avoid double BOS tokens if tokenizer already prepended BOS
        bos_id = self.processor.tokenizer.bos_token_id
        if bos_id is not None and labels.shape[1] > 0 and (labels[:, 0] == bos_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def save_training_curves(log_history: List[Dict[str, Any]], output_path: Path) -> None:
    """Save training loss and validation WER curves as a PNG chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_steps, train_loss = [], []
    eval_steps, eval_wer, eval_loss = [], [], []

    for row in log_history:
        step = row.get("step")
        if step is None:
            continue
        if "loss" in row and "eval_loss" not in row:
            train_steps.append(step)
            train_loss.append(row["loss"])
        if "eval_wer" in row:
            eval_steps.append(step)
            eval_wer.append(row["eval_wer"])
        if "eval_loss" in row:
            eval_loss.append((step, row["eval_loss"]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if train_steps:
        axes[0].plot(train_steps, train_loss, label="Train loss", linewidth=1.8)
    if eval_loss:
        axes[0].plot(
            [s for s, _ in eval_loss],
            [v for _, v in eval_loss],
            marker="o",
            label="Eval loss",
            linewidth=1.5,
        )
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    if eval_steps:
        axes[1].plot(eval_steps, eval_wer, marker="o", color="#d95f02", label="Val WER (%)")
        axes[1].set_title("Validation WER (%)")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("WER (%) — lower is better")
        axes[1].legend()
        axes[1].grid(alpha=0.25)
    else:
        axes[1].text(0.5, 0.5, "No eval_wer logged", ha="center", va="center")
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper with LoRA.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASET_PRESETS.keys()))
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output_dir", default="outputs/whisper_lora_run")
    parser.add_argument("--seed", type=int, default=42)

    # Optional dataset caps for fast smoke tests
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)

    # LoRA hyperparameters
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_epochs", type=float, default=3.0)
    parser.add_argument("--max_steps", type=int, default=-1, help="Override epochs if > 0.")
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=25)
    parser.add_argument("--generation_max_length", type=int, default=225)
    parser.add_argument("--no_fp16", action="store_true", help="Disable AMP FP16 (e.g., on CPU).")
    parser.add_argument("--no_grad_checkpointing", action="store_true")

    # Export / Hub options
    parser.add_argument("--merge_and_save", action="store_true", help="Save merged standalone model.")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HF repo ID.")
    return parser.parse_args()


def main() -> None:
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        set_seed,
    )

    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eda_dir = out_dir / "eda"
    adapter_dir = out_dir / "lora_adapter"
    merged_dir = out_dir / "merged_model"

    use_cuda = torch.cuda.is_available()
    use_fp16 = use_cuda and (not args.no_fp16)
    use_grad_ckpt = not args.no_grad_checkpointing

    print(f"[INFO] Device: {'CUDA (' + torch.cuda.get_device_name(0) + ')' if use_cuda else 'CPU'}")
    print(f"[INFO] Dataset: {args.dataset} | Model: {args.model_id} | FP16 AMP: {use_fp16}")

    raw_splits, preset = load_raw_splits(
        args.dataset,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
    )
    clean_splits, eda_stats = filter_and_summarize(raw_splits, str(eda_dir), preset)
    print("[INFO] EDA summary saved to", eda_dir / "eda_summary.json")

    processor = WhisperProcessor.from_pretrained(
        args.model_id,
        language=preset.whisper_language,
        task="transcribe",
    )
    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer

    def _prepare_batch(example: Dict[str, Any]) -> Dict[str, Any]:
        arr, sr = decode_audio_16k(example["audio"])
        input_features = feature_extractor(arr, sampling_rate=sr).input_features[0]
        labels = tokenizer(example["text"]).input_ids
        return {"input_features": input_features, "labels": labels, "label_len": len(labels)}

    print("[INFO] Extracting log-Mel features and tokenizing transcripts...")
    train_ds = clean_splits["train"].map(
        _prepare_batch,
        remove_columns=clean_splits["train"].column_names,
        desc="Preparing train",
    )
    val_ds = clean_splits["validation"].map(
        _prepare_batch,
        remove_columns=clean_splits["validation"].column_names,
        desc="Preparing validation",
    )

    # Filter out labels longer than Whisper decoder positional limit (448 tokens)
    train_ds = train_ds.filter(lambda x: x["label_len"] <= MAX_LABEL_LENGTH)
    val_ds = val_ds.filter(lambda x: x["label_len"] <= MAX_LABEL_LENGTH)
    train_ds = train_ds.remove_columns(["label_len"])
    val_ds = val_ds.remove_columns(["label_len"])
    print(f"[INFO] Ready samples -> train: {len(train_ds)}, validation: {len(val_ds)}")

    # Keep base weights in fp32 and rely on Trainer fp16=True AMP to avoid
    # "Attempting to unscale FP16 gradients" errors during LoRA training.
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.float32
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    model.generation_config.language = preset.whisper_language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    if use_grad_ckpt:
        # Required before get_peft_model() so gradient checkpointing tracks grads on frozen base
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    def compute_metrics(pred) -> Dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        pred_ids = np.where(pred_ids == -100, tokenizer.pad_token_id, pred_ids)
        label_ids = np.where(label_ids == -100, tokenizer.pad_token_id, label_ids)

        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer_pct, cer_pct, _ = compute_corpus_error_rates(label_str, pred_str, normalize=True)
        return {"wer": round(wer_pct, 4), "cer": round(cer_pct, 4)}

    eff_batch = max(1, args.batch_size * args.grad_accum)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / eff_batch))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, int(math.ceil(steps_per_epoch * args.num_epochs)))
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_steps=warmup_steps,  # Cross-compatible across transformers 4.x & 5.x (warmup_ratio removed in v5)
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        gradient_checkpointing=use_grad_ckpt,
        fp16=use_fp16,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        predict_with_generate=True,
        generation_max_length=args.generation_max_length,
        eval_accumulation_steps=4,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to=["none"],
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    train_result = trainer.train()
    model.config.use_cache = True

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    with open(out_dir / "training_log_history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    save_training_curves(trainer.state.log_history, out_dir / "training_curves.png")

    run_metadata = {
        "args": vars(args),
        "eda": eda_stats,
        "train_runtime_sec": round(float(train_result.metrics.get("train_runtime", 0.0)), 2),
        "train_loss": round(float(train_result.metrics.get("train_loss", 0.0)), 4),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_val_wer": trainer.state.best_metric,
    }
    with open(out_dir / "train_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2, ensure_ascii=False)

    print(f"[INFO] LoRA adapter saved to: {adapter_dir}")
    print(f"[INFO] Best validation WER: {trainer.state.best_metric}")

    if args.merge_and_save or args.push_to_hub:
        print("[INFO] Merging LoRA adapter into standalone model...")
        merged_model = model.merge_and_unload()
        merged_model.config.use_cache = True
        merged_model.generation_config.language = preset.whisper_language
        merged_model.generation_config.task = "transcribe"
        merged_model.generation_config.forced_decoder_ids = None
        if use_fp16:
            merged_model = merged_model.to(torch.float16)

        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
        processor.save_pretrained(str(merged_dir))
        print(f"[INFO] Merged model saved to: {merged_dir}")

        if args.push_to_hub:
            print(f"[INFO] Pushing merged model to Hugging Face Hub: {args.push_to_hub}")
            merged_model.push_to_hub(args.push_to_hub, private=False)
            processor.push_to_hub(args.push_to_hub, private=False)


if __name__ == "__main__":
    main()
