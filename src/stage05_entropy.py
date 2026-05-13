"""
src/stage05_entropy.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Stage 05: Shannon Entropy Computation
────────────────────────────────────────────────────────────────────────────────
PURPOSE
    Compute Shannon entropy per token and per utterance for each ASR model.

    Shannon entropy: H(X) = -Σ p(x) log p(x)
    Low  H → model is confident, prediction is stable.
    High H → model is uncertain, audio may be noisy or the language is hard.

    For each (sample_id, model) compute:
        • token_entropy_mean — mean of per-token entropy values
        • utterance_entropy  — same as token_entropy_mean (utterance-level)
        • entropy_var        — variance of per-token entropy values
        • entropy_density    — utterance_entropy / duration_seconds

    FALLBACK (Protocol §9):
        If only the chosen-token's log-prob is stored (not the full distribution),
        treat it as a Bernoulli over (chosen, 1−p):
            H = −p·log(p) − (1−p)·log(1−p)

REQUIRED INPUT
    outputs/inference_results.json  (from Stage 03)
    outputs/master_metadata.csv     (from Stage 01) — for duration lookup

REQUIRED OUTPUT
    outputs/entropy_metrics.csv
    Columns: sample_id, model, token_entropy_mean, utterance_entropy,
             entropy_var, entropy_density

HOW TO RUN
    python src/stage05_entropy.py

NEXT STAGE
    Stage 06 (stage06_stability.py) reads inference_results.json and
    master_metadata.csv to flag unstable samples.

CONTEXT FOR HANDOFF
    • Entropy is computed in nats (natural log) to align with information-
      theoretic conventions; can be converted to bits by dividing by ln(2).
    • entropy_density normalises for clip length so that long clips with high
      cumulative entropy are not unfairly penalised vs. short clips.
    • All-zero probability vectors (silent/blank outputs) yield H=0.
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
_EPS = 1e-10  # numerical stability floor


def _bernoulli_entropy(p: float) -> float:
    """
    Binary / Bernoulli Shannon entropy:
        H = -p·log(p) - (1-p)·log(1-p)
    Used as fallback when only the chosen token's probability is available.
    """
    p = float(np.clip(p, _EPS, 1.0 - _EPS))
    return -p * np.log(p) - (1.0 - p) * np.log(1.0 - p)


def _token_entropies_from_logprobs(logprobs: list[float]) -> np.ndarray:
    """
    Compute per-token Shannon entropy using the Bernoulli fallback.
    logprobs: list of log-probabilities for the chosen token at each step.
    Returns a numpy array of entropy values (nats).
    """
    entropies = []
    for lp in logprobs:
        p = float(np.exp(np.clip(lp, -30.0, 0.0)))
        entropies.append(_bernoulli_entropy(p))
    return np.array(entropies, dtype=np.float64)


def _entropy_stats(
    logprobs: list[float], duration_sec: float | None
) -> dict:
    """
    Return all four entropy statistics for one (sample, model) pair.
    """
    nan_row = {
        "token_entropy_mean": None,
        "utterance_entropy":  None,
        "entropy_var":        None,
        "entropy_density":    None,
    }

    if not logprobs:
        return nan_row

    entropies = _token_entropies_from_logprobs(logprobs)
    mean_h = float(np.mean(entropies))
    var_h  = float(np.var(entropies))

    density = None
    if duration_sec and duration_sec > 0:
        density = round(mean_h / duration_sec, 8)

    return {
        "token_entropy_mean": round(mean_h, 8),
        "utterance_entropy":  round(mean_h, 8),   # same as mean_h; kept for clarity
        "entropy_var":        round(var_h, 8),
        "entropy_density":    density,
    }


def main() -> None:
    inf_path   = PATHS.inference_results
    meta_path  = PATHS.master_metadata

    for p, name in [(inf_path, "inference_results.json"), (meta_path, "master_metadata.csv")]:
        if not Path(p).exists():
            log.error(f"{name} not found at {p}. Check previous stages.")
            sys.exit(1)

    log.info("=" * 70)
    log.info("Stage 05 — Shannon Entropy Computation")
    log.info(f"  Inference: {inf_path}")
    log.info(f"  Metadata : {meta_path}")
    log.info("=" * 70)

    with Path(inf_path).open("r", encoding="utf-8") as fh:
        data: dict = json.load(fh)

    meta_df = pd.read_csv(meta_path, encoding="utf-8")
    dur_lookup: dict[str, float] = dict(
        zip(meta_df["sample_id"], meta_df["duration"].fillna(0.0))
    )

    log.info(f"  Samples  : {len(data):,}")

    rows: list[dict] = []
    for sample_id, model_dict in data.items():
        duration = dur_lookup.get(sample_id, None)
        for model_key in MODEL_KEYS:
            entry = model_dict.get(model_key, {})
            logprobs: list[float] = entry.get("logprobs", [])
            stats = _entropy_stats(logprobs, duration)
            rows.append({"sample_id": sample_id, "model": model_key, **stats})

    df = pd.DataFrame(rows)
    out_path = PATHS.entropy_metrics
    df.to_csv(out_path, index=False, encoding="utf-8")

    log.info(f"\n✓ Saved entropy_metrics.csv → {out_path}")
    log.info(f"  Rows: {len(df):,}")

    log.info("\n── Mean utterance entropy per model ─────────────────────────────────")
    for model_key in MODEL_KEYS:
        sub = df[df["model"] == model_key]["utterance_entropy"].dropna()
        if len(sub):
            log.info(
                f"  {model_key:10s}: mean={sub.mean():.6f}  "
                f"median={sub.median():.6f}  max={sub.max():.6f}  n={len(sub):,}"
            )

    log.info("\nStage 05 complete. Next: run stage06_stability.py")


if __name__ == "__main__":
    main()
