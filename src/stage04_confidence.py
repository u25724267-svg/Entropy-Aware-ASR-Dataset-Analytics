"""
src/stage04_confidence.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Stage 04: Token Confidence Extraction
────────────────────────────────────────────────────────────────────────────────
PURPOSE
    Distil per-utterance confidence statistics from the raw token log-
    probabilities captured in Stage 03.

    For each (sample_id, model) pair compute:
        • mean_conf  — average token confidence = exp(mean(logprobs))
        • min_conf   — weakest link = exp(min(logprobs))
        • var_conf   — variance of exp(logprobs) across tokens

    These three scalars form the confidence dimension of the Shannon score
    computed in Stage 07.

REQUIRED INPUT
    outputs/inference_results.json  (from Stage 03)

REQUIRED OUTPUT
    outputs/token_confidence.csv
    Columns: sample_id, model, mean_conf, min_conf, var_conf

HOW TO RUN
    python src/stage04_confidence.py

NEXT STAGE
    Stage 05 (stage05_entropy.py) reads inference_results.json to compute
    Shannon entropy metrics.

CONTEXT FOR HANDOFF
    • logprobs stored in JSON are already log-probabilities (negative floats).
    • confidence = exp(logprob), so confidence ∈ [0, 1].
    • If a model entry has an empty logprobs list (inference failed), all three
      stats are set to NaN — these samples will be filtered out in Stage 07.
    • Models are keyed as 'whisper', 'w2v2', 'mms' inside inference_results.json.
────────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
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


def _confidence_stats(logprobs: list[float]) -> tuple[float, float, float]:
    """
    Compute (mean_conf, min_conf, var_conf) from a list of token log-probs.
    Returns (NaN, NaN, NaN) if the list is empty.
    """
    if not logprobs:
        return float("nan"), float("nan"), float("nan")
    probs = np.exp(np.array(logprobs, dtype=np.float64))
    return float(np.mean(probs)), float(np.min(probs)), float(np.var(probs))


def main() -> None:
    inf_path = PATHS.inference_results
    if not Path(inf_path).exists():
        log.error(f"inference_results.json not found at {inf_path}. Run Stage 03 first.")
        sys.exit(1)

    log.info("=" * 70)
    log.info("Stage 04 — Token Confidence Extraction")
    log.info(f"  Input: {inf_path}")
    log.info("=" * 70)

    with Path(inf_path).open("r", encoding="utf-8") as fh:
        data: dict = json.load(fh)

    log.info(f"  Loaded {len(data):,} samples")

    rows: list[dict] = []
    for sample_id, model_dict in data.items():
        for model_key in MODEL_KEYS:
            entry = model_dict.get(model_key, {})
            logprobs: list[float] = entry.get("logprobs", [])
            mean_c, min_c, var_c = _confidence_stats(logprobs)
            rows.append(
                {
                    "sample_id": sample_id,
                    "model":     model_key,
                    "mean_conf": round(mean_c, 6) if not np.isnan(mean_c) else None,
                    "min_conf":  round(min_c, 6)  if not np.isnan(min_c)  else None,
                    "var_conf":  round(var_c, 6)  if not np.isnan(var_c)  else None,
                }
            )

    df = pd.DataFrame(rows)
    out_path = PATHS.token_confidence
    df.to_csv(out_path, index=False, encoding="utf-8")

    log.info(f"\n✓ Saved token_confidence.csv → {out_path}")
    log.info(f"  Rows: {len(df):,}  ({len(df) // len(MODEL_KEYS):,} samples × {len(MODEL_KEYS)} models)")

    # Quick stats
    log.info("\n── Mean confidence per model ────────────────────────────────────────")
    for model_key in MODEL_KEYS:
        sub = df[df["model"] == model_key]["mean_conf"].dropna()
        if len(sub):
            log.info(f"  {model_key:10s}: mean={sub.mean():.4f}  median={sub.median():.4f}  n={len(sub):,}")

    log.info("\nStage 04 complete. Next: run stage05_entropy.py")


if __name__ == "__main__":
    main()
