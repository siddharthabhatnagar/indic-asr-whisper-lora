"""Central configuration for supported datasets, languages, and defaults."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class DatasetPreset:
    key: str
    hf_name: str
    hf_config: Optional[str]
    hf_revision: Optional[str]
    whisper_language: str
    display_name: str
    is_speaker_split: bool
    preferred_text_cols: Tuple[str, ...]
    speaker_col: Optional[str]


# Note:
# - google/fleurs does NOT provide an `en_in` config; it provides `hi_in` and `gu_in`.
# - We load google/fleurs via `refs/convert/parquet` so it works cleanly without legacy scripts.
# - ai4bharat/Svarah is a gated Parquet test-only benchmark (~9.6 hrs, 6,656 clips, 117 speakers).
#   Accept terms once on Hugging Face before using it; data_utils splits strictly by speaker_id.
DATASET_PRESETS: Dict[str, DatasetPreset] = {
    "fleurs_hi": DatasetPreset(
        key="fleurs_hi",
        hf_name="google/fleurs",
        hf_config="hi_in",
        hf_revision="refs/convert/parquet",
        whisper_language="hindi",
        display_name="Google FLEURS Hindi (hi_in)",
        is_speaker_split=False,
        preferred_text_cols=("transcription", "raw_transcription", "sentence", "text"),
        speaker_col="speaker_id",
    ),
    "fleurs_gu": DatasetPreset(
        key="fleurs_gu",
        hf_name="google/fleurs",
        hf_config="gu_in",
        hf_revision="refs/convert/parquet",
        whisper_language="gujarati",
        display_name="Google FLEURS Gujarati (gu_in)",
        is_speaker_split=False,
        preferred_text_cols=("transcription", "raw_transcription", "sentence", "text"),
        speaker_col="speaker_id",
    ),
    "svarah": DatasetPreset(
        key="svarah",
        hf_name="ai4bharat/Svarah",
        hf_config=None,
        hf_revision=None,
        whisper_language="english",
        display_name="AI4Bharat Svarah Indian English",
        is_speaker_split=True,
        preferred_text_cols=("text", "transcription", "sentence"),
        speaker_col="speaker_id",
    ),
}

DEFAULT_DATASET = "fleurs_hi"
DEFAULT_MODEL_ID = "openai/whisper-small"
TARGET_SAMPLE_RATE = 16000
MIN_DURATION_SEC = 0.2
MAX_DURATION_SEC = 30.0
MAX_LABEL_LENGTH = 448
