"""
src/stage02_preprocess.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Stage 02: Audio Preprocessing
────────────────────────────────────────────────────────────────────────────────
PURPOSE
    Bring every audio clip to a single canonical form so the three downstream
    ASR models see the same input distribution:
        • 16 000 Hz sample rate
        • mono channel
        • peak-normalized waveform (amplitude in [-1, 1])

    Clips that fail any quality check (corrupted, empty, < 1 second) are
    rejected and logged.

REQUIRED INPUT
    outputs/master_metadata.csv  (from Stage 01)

REQUIRED OUTPUT
    outputs/audio_clean/{sample_id}.wav   — normalized WAV files
    outputs/preprocessing_log.csv        — one row per sample: kept or rejected + reason

HOW TO RUN
    python src/stage02_preprocess.py
    python src/stage02_preprocess.py --workers 4   # override CPU count

NEXT STAGE
    Stage 03 (stage03_inference.py) reads the audio_clean/ directory and
    preprocessing_log.csv to know which samples to skip.

CONTEXT FOR HANDOFF
    • Peak normalization: waveform / max(|waveform|).  If the waveform is all
      zeros, we reject (silent clip).
    • We use joblib.Parallel for multi-core speed; n_jobs=-1 uses all cores.
    • Each cleaned WAV is saved as 16-bit PCM mono at 16 kHz using soundfile.
    • A checkpoint-style approach: if {sample_id}.wav already exists in
      audio_clean/, we skip it to make the stage resumable.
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


# ── Per-sample worker ─────────────────────────────────────────────────────────

def _process_sample(row: dict, out_dir: Path, sr: int, min_dur: float) -> dict:
    """
    Load, validate, normalize, and save one audio clip.
    Returns a dict with 'sample_id', 'status', 'reason'.
    """
    import librosa
    import soundfile as sf

    sample_id = row["sample_id"]
    src_path = row["audio_path"]
    out_path = out_dir / f"{sample_id}.wav"

    # ── Skip if already processed (resumable) ────────────────────────────────
    if out_path.exists():
        return {"sample_id": sample_id, "status": "skipped", "reason": "already_exists"}

    # ── Load ──────────────────────────────────────────────────────────────────
    try:
        waveform, _ = librosa.load(src_path, sr=sr, mono=True)
    except Exception as exc:
        return {"sample_id": sample_id, "status": "rejected", "reason": f"load_error: {exc}"}

    # ── Validate ──────────────────────────────────────────────────────────────
    if waveform is None or len(waveform) == 0:
        return {"sample_id": sample_id, "status": "rejected", "reason": "empty_audio"}

    duration_sec = len(waveform) / sr
    if duration_sec < min_dur:
        return {
            "sample_id": sample_id,
            "status": "rejected",
            "reason": f"too_short_{duration_sec:.2f}s",
        }

    peak = np.max(np.abs(waveform))
    if peak == 0.0:
        return {"sample_id": sample_id, "status": "rejected", "reason": "silent_clip"}

    # ── Normalize ─────────────────────────────────────────────────────────────
    waveform = waveform / peak

    # ── Save as 16-bit PCM WAV ────────────────────────────────────────────────
    try:
        sf.write(str(out_path), waveform, sr, subtype="PCM_16")
    except Exception as exc:
        return {"sample_id": sample_id, "status": "rejected", "reason": f"write_error: {exc}"}

    return {"sample_id": sample_id, "status": "kept", "reason": "ok"}


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    from joblib import Parallel, delayed
    from tqdm import tqdm

    metadata_path = PATHS.master_metadata
    if not metadata_path.exists():
        log.error(f"master_metadata.csv not found at {metadata_path}. Run Stage 01 first.")
        sys.exit(1)

    df = pd.read_csv(metadata_path, encoding="utf-8")
    log.info("=" * 70)
    log.info("Stage 02 — Audio Preprocessing")
    log.info(f"  Input   : {metadata_path} ({len(df):,} rows)")
    log.info(f"  Out dir : {PATHS.audio_clean_dir}")
    log.info(f"  SR      : {cfg.audio.sample_rate} Hz  mono={cfg.audio.mono}")
    log.info(f"  Min dur : {cfg.audio.min_duration_sec}s")
    log.info(f"  Workers : {args.workers}")
    log.info("=" * 70)

    out_dir = Path(PATHS.audio_clean_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = df.to_dict("records")

    results = Parallel(n_jobs=args.workers, verbose=0)(
        delayed(_process_sample)(
            row,
            out_dir,
            cfg.audio.sample_rate,
            cfg.audio.min_duration_sec,
        )
        for row in tqdm(records, desc="Preprocessing", unit="clip")
    )

    # ── Compile log ───────────────────────────────────────────────────────────
    log_df = pd.DataFrame(results)
    log_df.to_csv(PATHS.preprocessing_log, index=False, encoding="utf-8")

    # ── Summary ───────────────────────────────────────────────────────────────
    counts = log_df["status"].value_counts()
    log.info("\n── Preprocessing Summary ──────────────────────────────────────────")
    for status, n in counts.items():
        log.info(f"  {status:10s}: {n:,}")
    log.info(f"\n✓ Saved preprocessing_log.csv → {PATHS.preprocessing_log}")
    log.info("Stage 02 complete. Next: run stage03_inference.py")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 02 — Preprocess audio to 16 kHz mono peak-normalized WAV"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=cfg.audio.n_jobs,
        help="Number of parallel workers. -1 = all CPU cores (default).",
    )
    main(parser.parse_args())
