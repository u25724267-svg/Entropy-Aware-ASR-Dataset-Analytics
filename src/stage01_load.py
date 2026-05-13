"""
src/stage01_load.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Stage 01: Dataset Loading
────────────────────────────────────────────────────────────────────────────────
PURPOSE
    Download the ZA African Next Voices dataset from Hugging Face and produce a
    master metadata index (master_metadata.csv) that every later stage joins on.

REQUIRED OUTPUT
    outputs/master_metadata.csv
    Columns: sample_id, language, speaker_id, transcript, audio_path, duration

HOW TO RUN
    python src/stage01_load.py
    python src/stage01_load.py --splits train validation  # restrict splits
    python src/stage01_load.py --stream                   # streaming mode

NEXT STAGE
    Stage 02 (stage02_preprocess.py) reads master_metadata.csv and preprocesses
    every audio file listed under audio_path.

CONTEXT FOR HANDOFF
    • The dataset handle is: dsfsi-anv/za-african-next-voices
    • If the dataset has no explicit 'sample_id' field, we construct one as
      "{split}_{index:07d}".
    • audio_path stores the raw path as returned by the HF datasets library
      (typically a temporary cached file when not streaming).
    • duration is extracted from the audio array using librosa if not already
      present in the dataset metadata.
────────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Bootstrap sys.path so we can import configs/ from anywhere ────────────────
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


# ── Helpers ───────────────────────────────────────────────────────────────────

def _duration_from_audio(audio_dict: dict) -> float:
    """Compute duration (seconds) from an HF Audio feature dict."""
    try:
        array = np.asarray(audio_dict["array"], dtype=np.float32)
        sr = audio_dict.get("sampling_rate", cfg.audio.sample_rate)
        return float(len(array) / sr)
    except Exception:
        return float("nan")


def _extract_row(sample: dict, split_name: str, idx: int) -> dict:
    """
    Map one HF dataset row to the six canonical fields.

    The ZA African Next Voices dataset may expose fields under different names
    across versions; we apply a fallback chain for each field.
    """
    # ── sample_id ─────────────────────────────────────────────────────────────
    sample_id = (
        sample.get("id")
        or sample.get("sample_id")
        or sample.get("utterance_id")
        or f"{split_name}_{idx:07d}"
    )

    # ── language ──────────────────────────────────────────────────────────────
    language = (
        sample.get("language")
        or sample.get("lang")
        or sample.get("locale")
        or "unknown"
    )

    # ── speaker_id ────────────────────────────────────────────────────────────
    speaker_id = (
        sample.get("speaker_id")
        or sample.get("client_id")
        or sample.get("speaker")
        or "unknown"
    )

    # ── transcript ────────────────────────────────────────────────────────────
    transcript = (
        sample.get("sentence")
        or sample.get("transcript")
        or sample.get("text")
        or ""
    )

    # ── audio_path + duration ─────────────────────────────────────────────────
    audio = sample.get("audio") or {}
    audio_path = audio.get("path") or sample.get("audio_path") or ""
    duration = sample.get("duration") or _duration_from_audio(audio)

    return {
        "sample_id":  str(sample_id),
        "language":   str(language),
        "speaker_id": str(speaker_id),
        "transcript": str(transcript),
        "audio_path": str(audio_path),
        "duration":   round(float(duration), 4) if not np.isnan(float(duration)) else None,
        "split":      split_name,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    import datasets as hf_datasets  # heavy import — keep local

    repo_id = cfg.dataset.hf_repo
    use_stream = args.stream or cfg.dataset.stream
    target_splits = args.splits or cfg.dataset.splits or None  # None = all

    log.info("=" * 70)
    log.info("Stage 01 — Dataset Loading")
    log.info(f"  Repo    : {repo_id}")
    log.info(f"  Stream  : {use_stream}")
    log.info(f"  Splits  : {target_splits or 'all'}")
    log.info("=" * 70)

    # Load dataset (streaming or full)
    log.info("Downloading/loading dataset from Hugging Face …")
    ds = hf_datasets.load_dataset(repo_id, streaming=use_stream, trust_remote_code=True)

    # Normalise: if ds is a DatasetDict, iterate its splits; if IterableDataset, wrap it
    if hasattr(ds, "keys"):
        available_splits = list(ds.keys())
        log.info(f"  Available splits: {available_splits}")
        splits_to_process = (
            [s for s in target_splits if s in available_splits]
            if target_splits
            else available_splits
        )
    else:
        splits_to_process = ["train"]
        ds = {"train": ds}

    log.info(f"  Processing splits: {splits_to_process}")

    all_rows: list[dict] = []
    for split_name in splits_to_process:
        split_ds = ds[split_name]
        log.info(f"  Processing split '{split_name}' …")
        for idx, sample in enumerate(split_ds):
            row = _extract_row(sample, split_name, idx)
            all_rows.append(row)
            if (idx + 1) % 1000 == 0:
                log.info(f"    … {idx + 1:,} rows processed")

        log.info(f"  Split '{split_name}' done: {idx + 1:,} rows")  # noqa: F821

    # ── Build DataFrame ───────────────────────────────────────────────────────
    df = pd.DataFrame(all_rows)
    log.info(f"\nTotal rows: {len(df):,}")

    # Sanity-check: no duplicate sample_ids
    dupes = df["sample_id"].duplicated().sum()
    if dupes:
        log.warning(f"  ⚠ {dupes} duplicate sample_ids detected — making unique")
        df["sample_id"] = df["sample_id"] + "_" + df.groupby("sample_id").cumcount().astype(str).replace("0", "")
        df["sample_id"] = df["sample_id"].str.rstrip("_")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = PATHS.master_metadata
    df.to_csv(out_path, index=False, encoding="utf-8")
    log.info(f"\n✓ Saved master_metadata.csv → {out_path}")
    log.info(f"  Columns: {list(df.columns)}")

    # ── Per-language summary ──────────────────────────────────────────────────
    summary = (
        df.groupby(["language", "split"])
        .agg(
            rows=("sample_id", "count"),
            total_duration_h=("duration", lambda x: round(x.sum() / 3600, 2)),
        )
        .reset_index()
        .sort_values(["language", "split"])
    )

    log.info("\n── Per-language row count summary ──────────────────────────────────")
    log.info(summary.to_string(index=False))
    log.info("────────────────────────────────────────────────────────────────────")

    # Save summary alongside metadata
    summary_path = PATHS.outputs_dir / "language_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    log.info(f"✓ Saved language summary → {summary_path}")
    log.info("\nStage 01 complete. Next: run stage02_preprocess.py")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 01 — Download and index the ZA African Next Voices dataset"
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="Specific splits to process (e.g. train validation). Default: all.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use HuggingFace streaming mode (recommended for datasets > 50 GB).",
    )
    main(parser.parse_args())
