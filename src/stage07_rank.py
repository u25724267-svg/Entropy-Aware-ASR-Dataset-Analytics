"""
src/stage07_rank.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Stage 07: Shannon Speech Ranking
────────────────────────────────────────────────────────────────────────────────
PURPOSE
    Combine confidence and entropy into a single quality score and rank all
    utterances from highest (cleanest) to lowest quality.

    Shannon Score per (sample, model):
        S(d) = α · C(d)  −  β · H(d)

    where:
        C(d)  = Z-score normalised mean_conf
        H(d)  = Z-score normalised utterance_entropy
        α, β  = configurable weights (default 1.0 / 1.0 per the protocol)

    Final score per sample:
        S_mean = mean(S_whisper, S_w2v2, S_mms)

    Samples are then ranked descending by S_mean.

REQUIRED INPUT
    outputs/token_confidence.csv   (from Stage 04)
    outputs/entropy_metrics.csv    (from Stage 05)
    outputs/master_metadata.csv    (from Stage 01) — for language column

REQUIRED OUTPUT
    outputs/ranked_samples.csv
    Columns: sample_id, language, S_whisper, S_w2v2, S_mms, S_mean, rank

HOW TO RUN
    python src/stage07_rank.py
    python src/stage07_rank.py --alpha 1.5 --beta 0.8   # custom weights

NEXT STAGE
    Stage 08 (stage08_subsets.py) slices ranked_samples.csv into three quality
    subsets: Shannon-90, Shannon-70, Shannon-50.

CONTEXT FOR HANDOFF
    • Z-score normalisation is done per-model across all samples so models with
      different confidence scales are comparable.
    • Samples with NaN confidence or entropy (inference failed) receive a NaN
      Shannon score and are placed at the bottom of the ranking.
    • The --alpha / --beta CLI flags override the values in pipeline.yaml.
────────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Bootstrap ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.load import cfg, PATHS  # noqa: E402

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

MODEL_KEYS = ["whisper", "w2v2", "mms"]


def _zscore(series: pd.Series) -> pd.Series:
    """Z-score normalise a pandas Series (NaN-safe)."""
    mu  = series.mean(skipna=True)
    std = series.std(skipna=True)
    if std == 0 or pd.isna(std):
        return series - mu
    return (series - mu) / std


def main(args: argparse.Namespace) -> None:
    alpha = args.alpha
    beta  = args.beta

    conf_path  = PATHS.token_confidence
    entr_path  = PATHS.entropy_metrics
    meta_path  = PATHS.master_metadata

    for p, name in [
        (conf_path, "token_confidence.csv"),
        (entr_path, "entropy_metrics.csv"),
        (meta_path, "master_metadata.csv"),
    ]:
        if not Path(p).exists():
            log.error(f"{name} not found at {p}. Check previous stages.")
            sys.exit(1)

    log.info("=" * 70)
    log.info("Stage 07 — Shannon Speech Ranking")
    log.info(f"  alpha={alpha}  beta={beta}  S(d) = α·C(d) − β·H(d)")
    log.info("=" * 70)

    conf_df = pd.read_csv(conf_path, encoding="utf-8")
    entr_df = pd.read_csv(entr_path, encoding="utf-8")
    meta_df = pd.read_csv(meta_path, encoding="utf-8")[["sample_id", "language"]]

    # Merge confidence + entropy on (sample_id, model)
    merged = conf_df.merge(
        entr_df[["sample_id", "model", "utterance_entropy"]],
        on=["sample_id", "model"],
        how="outer",
    )

    log.info(f"  Merged rows: {len(merged):,}")

    # ── Z-score normalise per model ───────────────────────────────────────────
    for model_key in MODEL_KEYS:
        mask = merged["model"] == model_key
        merged.loc[mask, "z_conf"]  = _zscore(merged.loc[mask, "mean_conf"])
        merged.loc[mask, "z_entr"]  = _zscore(merged.loc[mask, "utterance_entropy"])

    # ── Compute S(d) ──────────────────────────────────────────────────────────
    merged["shannon_score"] = alpha * merged["z_conf"] - beta * merged["z_entr"]

    # ── Pivot to one row per sample_id ────────────────────────────────────────
    pivot = merged.pivot_table(
        index="sample_id",
        columns="model",
        values="shannon_score",
        aggfunc="first",
    ).reset_index()

    # Rename columns
    col_map = {m: f"S_{m}" for m in MODEL_KEYS}
    pivot = pivot.rename(columns=col_map)
    for col in [f"S_{m}" for m in MODEL_KEYS]:
        if col not in pivot.columns:
            pivot[col] = float("nan")

    # S_mean = mean across three models
    score_cols = [f"S_{m}" for m in MODEL_KEYS]
    pivot["S_mean"] = pivot[score_cols].mean(axis=1, skipna=True)

    # Merge language
    pivot = pivot.merge(meta_df.drop_duplicates("sample_id"), on="sample_id", how="left")

    # Rank descending (NaN at bottom)
    pivot = pivot.sort_values("S_mean", ascending=False, na_position="last").reset_index(drop=True)
    pivot["rank"] = pivot.index + 1

    # Select and round output columns
    output_cols = ["sample_id", "language"] + score_cols + ["S_mean", "rank"]
    pivot = pivot[output_cols].round(6)

    out_path = PATHS.ranked_samples
    pivot.to_csv(out_path, index=False, encoding="utf-8")

    log.info(f"\n✓ Saved ranked_samples.csv → {out_path}")
    log.info(f"  Total samples ranked: {len(pivot):,}")

    # Summary
    log.info("\n── Shannon Score Distribution ───────────────────────────────────────")
    s = pivot["S_mean"].dropna()
    log.info(f"  min={s.min():.4f}  25%={s.quantile(0.25):.4f}  "
             f"median={s.median():.4f}  75%={s.quantile(0.75):.4f}  max={s.max():.4f}")

    log.info("\nStage 07 complete. Next: run stage08_subsets.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 07 — Rank utterances by Shannon quality score"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=cfg.ranking.alpha,
        help=f"Confidence weight (default: {cfg.ranking.alpha})",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=cfg.ranking.beta,
        help=f"Entropy weight (default: {cfg.ranking.beta})",
    )
    main(parser.parse_args())
