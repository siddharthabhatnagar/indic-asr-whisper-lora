### Evaluation Results (fleurs_hi | Tesla T4)
| Model | WER (%) ↓ | CER (%) ↓ | Mean Latency (ms) ↓ | P95 (ms) ↓ | RTF ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`openai/whisper-small`) | 69.59 | 35.03 | 1800.84 | 3247.12 | 0.1628 |
| Fine-tuned (LoRA r=32) | 34.3 | 12.63 | 1678.04 | 2705.79 | 0.1517 |

- **WER change:** +35.29 percentage points (+50.7% relative)
- **CER change:** +22.40 percentage points

**Project Summary:**
I fine-tuned `openai/whisper-small` with LoRA (`peft`, r=32, alpha=64, FP16 AMP on Tesla T4) on `fleurs_hi` (2115 train / 239 val / 200 test clips after EDA & filtering to 16 kHz <=30s). I built Unicode-safe Indic text normalization (preserving matras/combining marks), evaluated the pretrained baseline first, trained with WER-based checkpoint selection, and analyzed error cases. Test WER changed from 69.59% to 34.3% (+50.7% relative) and CER from 35.03% to 12.63%, with 1678.04 ms mean latency (RTF 0.1517).
