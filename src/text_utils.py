"""Unicode-safe text normalization and error-rate helpers for Indic & English ASR.

Why not EnglishTextNormalizer or `re.sub(r"[^\\w\\s]", "", text)`?
In Unicode, Devanagari and Gujarati vowel signs (matras like ा, ि, ी, ु, े, ो),
anusvara (ं), and virama (्) belong to combining mark categories (`Mn`, `Mc`),
NOT letter category (`L`). Naive regex stripping deletes matras and corrupts WER/CER!
This module preserves all `L*`, `M*`, and `N*` characters while removing punctuation,
symbols, Devanagari danda/double-danda, and redundant whitespace.
"""

import re
import unicodedata
from typing import Iterable, List, Optional, Sequence, Tuple

_WHITESPACE_RE = re.compile(r"\s+")
# Common Indic sentence punctuation and invisible format characters
_EXTRA_DROP_CHARS = {"\u200b", "\u200c", "\u200d", "\ufeff", "।", "॥"}


def normalize_asr_text(text: Optional[str], lowercase: bool = True) -> str:
    """Normalize ASR reference or hypothesis text safely for Indic and Latin scripts."""
    if not text:
        return ""

    # NFC ensures canonical composition across Devanagari / Gujarati / Latin text
    normalized = unicodedata.normalize("NFC", str(text))
    if lowercase:
        normalized = normalized.lower()

    out_chars: List[str] = []
    for ch in normalized:
        if ch in _EXTRA_DROP_CHARS:
            out_chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        # Keep Letters (L*), Marks/Matras (M*), Numbers (N*), and whitespace (Z*)
        if cat[0] in ("L", "M", "N"):
            out_chars.append(ch)
        elif cat[0] == "Z" or ch in ("\t", "\n", "\r"):
            out_chars.append(" ")
        elif ch in ("'", "-", "’", "–", "—"):
            # Keep word boundaries clean for hyphenated words; drop apostrophe artifacts
            out_chars.append(" " if ch in ("-", "–", "—") else "")
        else:
            # Punctuation (P*), symbols (S*), control/format chars -> space boundary
            out_chars.append(" ")

    return _WHITESPACE_RE.sub(" ", "".join(out_chars)).strip()


def _levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Standard O(min(n, m)) space Levenshtein edit distance."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    if m > n:
        ref, hyp = hyp, ref
        n, m = m, n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


def compute_corpus_error_rates(
    references: Iterable[str],
    hypotheses: Iterable[str],
    normalize: bool = True,
) -> Tuple[float, float, int]:
    """Compute corpus-level WER (%) and CER (%) ignoring empty normalized references.

    Returns:
        (wer_percent, cer_percent, num_evaluated_samples)
    """
    total_word_edits = 0
    total_words = 0
    total_char_edits = 0
    total_chars = 0
    kept = 0

    for ref_raw, hyp_raw in zip(references, hypotheses):
        ref = normalize_asr_text(ref_raw) if normalize else (ref_raw or "").strip()
        hyp = normalize_asr_text(hyp_raw) if normalize else (hyp_raw or "").strip()
        if not ref:
            continue

        ref_words = ref.split()
        hyp_words = hyp.split()
        total_word_edits += _levenshtein_distance(ref_words, hyp_words)
        total_words += len(ref_words)

        ref_chars = list(ref)
        hyp_chars = list(hyp)
        total_char_edits += _levenshtein_distance(ref_chars, hyp_chars)
        total_chars += len(ref_chars)
        kept += 1

    if total_words == 0 or total_chars == 0:
        return 0.0, 0.0, 0

    wer_pct = 100.0 * total_word_edits / total_words
    cer_pct = 100.0 * total_char_edits / total_chars
    return wer_pct, cer_pct, kept


def compute_sample_wer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """Compute single-utterance WER (%) for error-analysis sorting."""
    ref = normalize_asr_text(reference) if normalize else (reference or "").strip()
    hyp = normalize_asr_text(hypothesis) if normalize else (hypothesis or "").strip()
    ref_words = ref.split()
    if not ref_words:
        return 0.0
    return 100.0 * _levenshtein_distance(ref_words, hyp.split()) / len(ref_words)
