"""Zero-dependency unit tests for normalization, error rates, config, and speaker splits."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATASET_PRESETS
from src.data_utils import assign_speaker_splits, detect_text_column
from src.text_utils import (
    compute_corpus_error_rates,
    compute_sample_wer,
    normalize_asr_text,
)


class TestTextUtils(unittest.TestCase):
    def test_hindi_matras_and_danda_preserved(self):
        raw = "नमस्ते, यह वीडियो कॉल के लिए परीक्षण है।\u200b"
        norm = normalize_asr_text(raw)
        # Ensure vowel signs / matras and virama remain intact while punctuation/danda drop
        self.assertEqual(norm, "नमस्ते यह वीडियो कॉल के लिए परीक्षण है")

    def test_gujarati_matras_preserved(self):
        raw = "નમસ્તે, આ વૉઇસ મોડેલ માટે પરીક્ષણ છે!"
        norm = normalize_asr_text(raw)
        self.assertEqual(norm, "નમસ્તે આ વૉઇસ મોડેલ માટે પરીક્ષણ છે")

    def test_english_punctuation_and_case(self):
        raw = "Hello, World! Real-time AI voice-agent's test."
        self.assertEqual(normalize_asr_text(raw), "hello world real time ai voice agents test")

    def test_corpus_wer_and_cer(self):
        refs = ["एक दो तीन चार", "hello world!"]
        hyps = ["एक दो पांच चार", "hello world"]
        wer, cer, n = compute_corpus_error_rates(refs, hyps)
        self.assertEqual(n, 2)
        # 1 word substitution out of 6 total words -> 16.67% WER
        self.assertAlmostEqual(wer, 100.0 / 6.0, places=3)
        self.assertGreater(cer, 0.0)
        self.assertLess(cer, 25.0)

    def test_empty_reference_skipped(self):
        wer, cer, n = compute_corpus_error_rates(["", "।"], ["something", "else"])
        self.assertEqual((wer, cer, n), (0.0, 0.0, 0))

    def test_sample_wer_exact_match(self):
        self.assertEqual(compute_sample_wer("नमस्ते!", "नमस्ते"), 0.0)
        self.assertEqual(compute_sample_wer("a b c d", "a x c d"), 25.0)


class TestDataUtils(unittest.TestCase):
    def test_speaker_disjoint_split_has_zero_leakage(self):
        # 20 speakers, 5 clips each
        speakers = [f"spk_{i // 5}" for i in range(100)]
        splits = assign_speaker_splits(speakers, train_ratio=0.8, val_ratio=0.1, seed=42)

        all_indices = splits["train"] + splits["validation"] + splits["test"]
        self.assertEqual(sorted(all_indices), list(range(100)))

        train_spk = {speakers[i] for i in splits["train"]}
        val_spk = {speakers[i] for i in splits["validation"]}
        test_spk = {speakers[i] for i in splits["test"]}

        self.assertTrue(train_spk.isdisjoint(val_spk))
        self.assertTrue(train_spk.isdisjoint(test_spk))
        self.assertTrue(val_spk.isdisjoint(test_spk))
        self.assertEqual(len(train_spk), 16)
        self.assertEqual(len(val_spk), 2)
        self.assertEqual(len(test_spk), 2)

    def test_speaker_split_reproducible(self):
        speakers = [f"spk_{i}" for i in range(15)]
        s1 = assign_speaker_splits(speakers, seed=7)
        s2 = assign_speaker_splits(speakers, seed=7)
        self.assertEqual(s1, s2)

    def test_detect_text_column(self):
        self.assertEqual(
            detect_text_column(["id", "audio", "transcription"], DATASET_PRESETS["fleurs_hi"]),
            "transcription",
        )
        self.assertEqual(
            detect_text_column(["audio", "text", "speaker_id"], DATASET_PRESETS["svarah"]),
            "text",
        )


class TestNotebookIntegrity(unittest.TestCase):
    def test_colab_notebook_is_valid_nbformat_v4(self):
        nb_path = ROOT / "notebooks" / "Indic_ASR_Whisper_LoRA_Colab.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 8)
        for cell in nb["cells"]:
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            self.assertIsInstance(cell["source"], list)


if __name__ == "__main__":
    unittest.main()
