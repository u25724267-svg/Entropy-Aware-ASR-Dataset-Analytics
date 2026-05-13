"""
run_pipeline.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Full Pipeline Orchestrator
────────────────────────────────────────────────────────────────────────────────
Runs all 9 stages in sequence.  Individual stages can be skipped with --start.

Usage
-----
    # Run the full pipeline from the beginning
    python run_pipeline.py

    # Resume from Stage 05 (e.g. after Stage 04 already ran)
    python run_pipeline.py --start 5

    # Run a single stage
    python run_pipeline.py --start 7 --end 7

    # Pass extra args to Stage 03/07
    python run_pipeline.py --start 7 --end 7 --alpha 1.5 --beta 0.8
────────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
import time
from pathlib import Path

# ── Bootstrap ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PIPELINE] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


STAGE_MODULES = [
    (1, "src.stage01_load",       "main"),
    (2, "src.stage02_preprocess", "main"),
    (3, "src.stage03_inference",  "main"),
    (4, "src.stage04_confidence", "main"),
    (5, "src.stage05_entropy",    "main"),
    (6, "src.stage06_stability",  "main"),
    (7, "src.stage07_rank",       "main"),
    (8, "src.stage08_subsets",    "main"),
    (9, "src.stage09_cluster",    "main"),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 1 pipeline orchestrator — runs all 9 stages in sequence"
    )
    parser.add_argument("--start",  type=int, default=1, help="Start from this stage number (1–9)")
    parser.add_argument("--end",    type=int, default=9, help="Stop after this stage number (1–9)")
    parser.add_argument("--device", default=None, help="Device override for Stage 03/09 (cuda/cpu)")
    parser.add_argument("--alpha",  type=float, default=None, help="Shannon score alpha (Stage 07)")
    parser.add_argument("--beta",   type=float, default=None, help="Shannon score beta (Stage 07)")
    parser.add_argument("--stream", action="store_true", help="Streaming mode for Stage 01")
    args = parser.parse_args()

    log.info("=" * 70)
    log.info("DSFSI · Series I · Day 1 — Pipeline Orchestrator")
    log.info(f"  Stages: {args.start} → {args.end}")
    log.info("=" * 70)

    for stage_num, module_path, func_name in STAGE_MODULES:
        if stage_num < args.start or stage_num > args.end:
            continue

        log.info(f"\n{'─' * 70}")
        log.info(f"  Starting Stage {stage_num:02d} …")
        t0 = time.perf_counter()

        module = importlib.import_module(module_path)
        fn = getattr(module, func_name)

        # Build a minimal argparse.Namespace for each stage
        stage_args = argparse.Namespace(
            stream=(args.stream if stage_num == 1 else False),
            splits=None,
            workers=-1,
            device=(args.device or "cuda"),
            alpha=(args.alpha if args.alpha is not None else 1.0),
            beta=(args.beta  if args.beta  is not None else 1.0),
        )

        try:
            fn(stage_args) if stage_num not in (4, 5, 6, 8) else fn()
        except Exception as exc:
            log.error(f"Stage {stage_num:02d} FAILED: {exc}", exc_info=True)
            sys.exit(1)

        elapsed = time.perf_counter() - t0
        log.info(f"  Stage {stage_num:02d} done in {elapsed:.1f}s")

    log.info("\n" + "=" * 70)
    log.info("All stages complete. Day 1 deliverables are in outputs/")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
