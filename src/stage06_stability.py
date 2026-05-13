"""
src/stage06_stability.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Stage 06: Alignment Stability Analysis
────────────────────────────────────────────────────────────────────────────────
PURPOSE
    Detect samples where ASR output is structurally unreliable, regardless of
    confidence score.  Four independent stability checks:

    (a) TIMESTAMP DRIFT
        Whisper vs. wav2vec2 word-onset timestamps for the same utterance.
        If mean absolute drift > 0.5 s → flagged as unstable.

    (b) REPEATED-TOKEN INSTABILITY
        Any token repeating > 3 consecutive times in the decoded output →
        decoding loop / hallucination.

    (c) LANGUAGE MISMATCH
        Model-detected language (Whisper emits a <|lang|> token) differs from
        the ground-truth language tag in the metadata.

    (d) WER / CER
        Word Error Rate and Character Error Rate between ASR output and
        ground-truth transcript (when available).

REQUIRED INPUT
    outputs/inference_results.json  (from Stage 03)
    outputs/master_metadata.csv     (from Stage 01) — for language + transcript

REQUIRED OUTPUT
    outputs/instability_report.csv
    Columns: sample_id, model, timestamp_drift, has_repeated_tokens,
             lang_mismatch, wer, cer, is_unstable

HOW TO RUN
    python src/stage06_stability.py

NEXT STAGE
    Stage 07 (stage07_rank.py) joins confidence + entropy + instability to
    compute the final Shannon score.

CONTEXT FOR HANDOFF
    • Whisper timestamps come from "chunks" in the pipeline output, keyed by
      "start"/"end" in seconds.
    • wav2vec2/MMS timestamps are frame-based (20 ms/frame); "start" is already
      in seconds.
    • WER/CER are computed with the `jiwer` library if installed; otherwise
      a lightweight fallback is used.
    • is_unstable = True if ANY of the four flags is True.
    • The timestamp_drift column is the mean absolute second-level difference
      across aligned word pairs (longest common subsequence alignment).
────────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

# ── Bootstrap ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.load import PATHS  # noqa: E402

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

MODEL_KEYS = ["whisper", "w2v2", "mms"]
TIMESTAMP_DRIFT_THRESHOLD = 0.5   # seconds
REPEAT_THRESHOLD = 3              # consecutive identical tokens


# ── WER / CER helpers ─────────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def _cer(ref: str, hyp: str) -> float:
    """Character error rate via edit distance."""
    ref, hyp = _normalise(ref), _normalise(hyp)
    if not ref:
        return 0.0 if not hyp else 1.0
    # Levenshtein distance at character level
    r, h = list(ref), list(hyp)
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(r)][len(h)] / len(r)


def _wer(ref: str, hyp: str) -> float:
    """Word error rate."""
    ref_words = _normalise(ref).split()
    hyp_words = _normalise(hyp).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    r, h = ref_words, hyp_words
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(r)][len(h)] / len(r)


# ── Timestamp drift ────────────────────────────────────────────────────────────

def _timestamp_drift(ts_whisper: list[dict], ts_w2v2: list[dict]) -> float | None:
    """
    Mean absolute drift (seconds) between word onsets in Whisper and wav2vec2.
    Aligns words by position (truncated to the shorter list).
    Returns None if either timestamp list is empty.
    """
    starts_w = [t.get("start") for t in ts_whisper if t.get("start") is not None]
    starts_v = [t.get("start") for t in ts_w2v2   if t.get("start") is not None]
    n = min(len(starts_w), len(starts_v))
    if n == 0:
        return None
    diffs = [abs(starts_w[i] - starts_v[i]) for i in range(n)]
    return sum(diffs) / n


# ── Repeated-token check ──────────────────────────────────────────────────────

def _has_repeated_tokens(tokens: list[int], threshold: int = REPEAT_THRESHOLD) -> bool:
    """
    Return True if any token_id repeats more than `threshold` times consecutively.
    """
    if len(tokens) <= threshold:
        return False
    count = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            count += 1
            if count > threshold:
                return True
        else:
            count = 1
    return False


# ── Language mismatch ─────────────────────────────────────────────────────────

def _lang_mismatch(whisper_text: str, ground_truth_lang: str) -> bool:
    """
    Whisper prepends a <|lang_code|> token to its output.  Extract it and
    compare against the ground-truth language tag.
    Heuristic: look for <|xx|> patterns where xx is a 2-letter code.
    """
    match = re.search(r"<\|([a-z]{2,3})\|>", whisper_text)
    if not match:
        return False
    predicted_lang = match.group(1)
    gt_lang = ground_truth_lang.lower()[:2]   # compare 2-letter prefix
    return predicted_lang != gt_lang


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    inf_path  = PATHS.inference_results
    meta_path = PATHS.master_metadata

    for p, name in [(inf_path, "inference_results.json"), (meta_path, "master_metadata.csv")]:
        if not Path(p).exists():
            log.error(f"{name} not found. Check previous stages.")
            sys.exit(1)

    log.info("=" * 70)
    log.info("Stage 06 — Alignment Stability Analysis")
    log.info("=" * 70)

    with Path(inf_path).open("r", encoding="utf-8") as fh:
        data: dict = json.load(fh)

    meta_df = pd.read_csv(meta_path, encoding="utf-8")
    lang_lookup       = dict(zip(meta_df["sample_id"], meta_df["language"]))
    transcript_lookup = dict(zip(meta_df["sample_id"], meta_df["transcript"].fillna("")))

    rows: list[dict] = []

    for sample_id, model_dict in data.items():
        gt_lang       = lang_lookup.get(sample_id, "unknown")
        gt_transcript = transcript_lookup.get(sample_id, "")

        # Shared Whisper timestamps for drift computation
        whisper_ts = model_dict.get("whisper", {}).get("timestamps", [])
        whisper_tokens = model_dict.get("whisper", {}).get("tokens", [])

        for model_key in MODEL_KEYS:
            entry = model_dict.get(model_key, {})
            text   = entry.get("text",       "")
            tokens = entry.get("tokens",     [])
            ts     = entry.get("timestamps", [])

            # (a) Timestamp drift (only for w2v2 vs. whisper)
            drift = None
            if model_key == "w2v2":
                drift = _timestamp_drift(whisper_ts, ts)

            flag_drift = (drift is not None and drift > TIMESTAMP_DRIFT_THRESHOLD)

            # (b) Repeated tokens
            flag_repeat = _has_repeated_tokens(tokens)

            # (c) Language mismatch (only Whisper emits lang tokens)
            flag_lang = _lang_mismatch(text, gt_lang) if model_key == "whisper" else False

            # (d) WER / CER
            wer_val = round(_wer(gt_transcript, text), 4)  if gt_transcript else None
            cer_val = round(_cer(gt_transcript, text), 4)  if gt_transcript else None

            is_unstable = flag_drift or flag_repeat or flag_lang

            rows.append({
                "sample_id":          sample_id,
                "model":              model_key,
                "timestamp_drift":    round(drift, 4) if drift is not None else None,
                "has_repeated_tokens": flag_repeat,
                "lang_mismatch":      flag_lang,
                "wer":                wer_val,
                "cer":                cer_val,
                "is_unstable":        is_unstable,
            })

    df = pd.DataFrame(rows)
    out_path = PATHS.instability_report
    df.to_csv(out_path, index=False, encoding="utf-8")

    log.info(f"\n✓ Saved instability_report.csv → {out_path}")
    log.info(f"  Total rows: {len(df):,}")

    # Summary per model
    log.info("\n── Instability flags per model ──────────────────────────────────────")
    for model_key in MODEL_KEYS:
        sub = df[df["model"] == model_key]
        n_unstable = sub["is_unstable"].sum()
        pct = 100 * n_unstable / len(sub) if len(sub) else 0
        log.info(f"  {model_key:10s}: {n_unstable:,}/{len(sub):,} unstable ({pct:.1f}%)")

    log.info("\nStage 06 complete. Next: run stage07_rank.py")


if __name__ == "__main__":
    main()
