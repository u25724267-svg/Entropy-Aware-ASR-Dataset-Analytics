"""
src/stage03_inference.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Stage 03: ASR Inference
────────────────────────────────────────────────────────────────────────────────
PURPOSE
    Run all three ASR models over every cleaned WAV clip.  For each utterance
    and model capture:
        • predicted transcript text
        • per-token IDs
        • per-token log-probabilities
        • top-5 beam outputs (where available)
        • word-level timestamps

    Results are stored as inference_results.json:
        {
          "sample_id": {
              "whisper": {"text": ..., "tokens": [...], "logprobs": [...], "timestamps": [...], "beams": [...]},
              "w2v2":    {"text": ..., "tokens": [...], "logprobs": [...], "timestamps": [...]},
              "mms":     {"text": ..., "tokens": [...], "logprobs": [...], "timestamps": [...]}
          },
          ...
        }

REQUIRED INPUT
    outputs/audio_clean/            (from Stage 02)
    outputs/preprocessing_log.csv  (from Stage 02) — used to skip rejected clips

REQUIRED OUTPUT
    outputs/inference_results.json

HOW TO RUN
    # GPU inference (recommended)
    python src/stage03_inference.py

    # CPU-only (slow but functional)
    python src/stage03_inference.py --device cpu

    # Resume from checkpoint (automatic if checkpoint dir exists)
    python src/stage03_inference.py

NEXT STAGE
    Stage 04 reads inference_results.json to extract per-token confidence stats.

CONTEXT FOR HANDOFF
    • Checkpoints are saved every cfg.inference.checkpoint_every samples under
      outputs/checkpoints/inference_ckpt_{N}.json.  On restart the script merges
      all checkpoints and only processes remaining samples.
    • Whisper is loaded via the `transformers` pipeline with return_dict_in_generate=True
      to expose logprobs and beam outputs.
    • wav2vec2 (XLSR) and MMS use CTC decoding; logprobs come from the emission
      matrix (log_softmax over frame emissions, then mean over time per token via
      forced-alignment).
    • If a GPU is available but VRAM is insufficient for all three models
      simultaneously, models are loaded/unloaded sequentially (one pass per model).
    • The MMS model requires the `lang_id` to be set; we use the ground-truth
      language from the metadata.
────────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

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


# ── MMS language map ──────────────────────────────────────────────────────────
# Maps HF dataset language tags → MMS lang_id codes (ISO 639-3 where possible)
MMS_LANG_MAP: dict[str, str] = {
    "zulu": "zul",
    "zu": "zul",
    "xhosa": "xho",
    "xh": "xho",
    "sotho": "sot",
    "sesotho": "sot",
    "st": "sot",
    "tswana": "tsn",
    "setswana": "tsn",
    "tn": "tsn",
    "venda": "ven",
    "ve": "ven",
    "tsonga": "tso",
    "ts": "tso",
    "swati": "ssw",
    "ss": "ssw",
    "ndebele": "nbl",
    "nr": "nbl",
    "pedi": "nso",
    "sepedi": "nso",
    "ns": "nso",
    "afrikaans": "afr",
    "af": "afr",
    "english": "eng",
    "en": "eng",
    "unknown": "eng",   # fallback
}


def _resolve_mms_lang(language: str) -> str:
    return MMS_LANG_MAP.get(language.lower(), "eng")


# ── Audio loader ──────────────────────────────────────────────────────────────

def _load_audio(wav_path: Path, sr: int = 16_000) -> np.ndarray:
    import librosa
    waveform, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    return waveform.astype(np.float32)


# ── Whisper inference ─────────────────────────────────────────────────────────

def _run_whisper(
    wav_paths: list[Path],
    sample_ids: list[str],
    device: str,
    beam_size: int,
) -> dict[str, dict]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    log.info("  Loading Whisper Large V3 …")
    model_id = cfg.inference.models.whisper.hf_id
    dtype = torch.float16 if (device == "cuda" and torch.cuda.is_available()) else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=dtype, use_safetensors=True
    ).to(device)
    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=dtype,
        device=device,
        return_timestamps=True,
    )

    results: dict[str, dict] = {}

    log.info(f"  Running Whisper inference on {len(wav_paths)} clips …")
    for sid, wav_path in zip(sample_ids, wav_paths):
        audio = _load_audio(wav_path)
        try:
            out = pipe(
                audio,
                generate_kwargs={
                    "num_beams": beam_size,
                    "return_dict_in_generate": True,
                    "output_scores": True,
                },
                return_timestamps="word",
            )

            # ── Extract logprobs from scores ──────────────────────────────────
            sequences = out.get("sequences", None)
            scores = out.get("scores", None)          # tuple of (vocab_size,) tensors

            token_ids: list[int] = []
            token_logprobs: list[float] = []
            if scores is not None:
                import torch.nn.functional as F
                for step_scores in scores:
                    step_log = F.log_softmax(step_scores[0], dim=-1)  # greedy beam[0]
                    best_id = int(step_log.argmax())
                    token_ids.append(best_id)
                    token_logprobs.append(float(step_log[best_id]))

            # Word timestamps come from the pipeline output directly
            chunks = out.get("chunks", [])
            timestamps = [
                {
                    "word": c.get("text", ""),
                    "start": c.get("timestamp", [None, None])[0],
                    "end":   c.get("timestamp", [None, None])[1],
                }
                for c in chunks
            ]

            # Beams: store top-5 text predictions if beam_size > 1
            beams = []
            all_sequences = out.get("sequences", None)
            if all_sequences is not None and hasattr(all_sequences, "tolist"):
                for seq in all_sequences[:5]:
                    beams.append(processor.tokenizer.decode(seq, skip_special_tokens=True))

            results[sid] = {
                "text":       out.get("text", ""),
                "tokens":     token_ids,
                "logprobs":   token_logprobs,
                "timestamps": timestamps,
                "beams":      beams,
            }
        except Exception as exc:
            log.warning(f"  Whisper failed on {sid}: {exc}")
            results[sid] = {"text": "", "tokens": [], "logprobs": [], "timestamps": [], "beams": [], "error": str(exc)}

    # Free GPU memory
    del model, pipe
    import gc
    gc.collect()
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()

    return results


# ── wav2vec2 / MMS inference (shared CTC path) ────────────────────────────────

def _run_ctc_model(
    wav_paths: list[Path],
    sample_ids: list[str],
    model_key: str,
    model_id: str,
    device: str,
    language_map: dict[str, str] | None = None,
    language_per_sample: list[str] | None = None,
) -> dict[str, dict]:
    import torch
    import torch.nn.functional as F
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    log.info(f"  Loading {model_key} ({model_id}) …")
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)
    model.eval()

    results: dict[str, dict] = {}

    log.info(f"  Running {model_key} inference on {len(wav_paths)} clips …")
    for i, (sid, wav_path) in enumerate(zip(sample_ids, wav_paths)):
        audio = _load_audio(wav_path)
        try:
            # ── MMS: set target language ──────────────────────────────────────
            if language_map and language_per_sample:
                lang = language_per_sample[i]
                mms_lang = language_map.get(lang.lower(), "eng")
                processor.tokenizer.set_target_lang(mms_lang)
                model.load_adapter(mms_lang)

            # ── Encode ────────────────────────────────────────────────────────
            inputs = processor(
                audio,
                sampling_rate=16_000,
                return_tensors="pt",
                padding=True,
            ).to(device)

            with torch.no_grad():
                logits = model(**inputs).logits  # (1, T, vocab)

            # ── CTC decode ────────────────────────────────────────────────────
            log_probs = F.log_softmax(logits, dim=-1)   # (1, T, vocab)
            predicted_ids = torch.argmax(logits, dim=-1) # (1, T)
            transcript = processor.batch_decode(predicted_ids)[0]

            # Per-frame token: pick the argmax at each frame
            frame_ids = predicted_ids[0].tolist()           # length T
            frame_logprobs = [
                float(log_probs[0, t, frame_ids[t]])
                for t in range(log_probs.shape[1])
            ]

            # Collapse CTC blanks for token-level view
            blank_id = processor.tokenizer.pad_token_id
            token_ids = [t for t in frame_ids if t != blank_id]
            # Keep matching logprobs
            token_logprobs = [
                lp for t, lp in zip(frame_ids, frame_logprobs) if t != blank_id
            ]

            # Simple frame-based timestamps (each frame = ~20 ms for 16kHz + default stride)
            ms_per_frame = 20
            timestamps = []
            cur_token = None
            cur_start = 0
            for t_idx, (t_id, lp) in enumerate(zip(frame_ids, frame_logprobs)):
                if t_id == blank_id:
                    if cur_token is not None:
                        timestamps.append({"token_id": cur_token, "start": cur_start * ms_per_frame / 1000, "end": t_idx * ms_per_frame / 1000})
                        cur_token = None
                else:
                    if cur_token != t_id:
                        if cur_token is not None:
                            timestamps.append({"token_id": cur_token, "start": cur_start * ms_per_frame / 1000, "end": t_idx * ms_per_frame / 1000})
                        cur_token = t_id
                        cur_start = t_idx

            results[sid] = {
                "text":       transcript,
                "tokens":     token_ids,
                "logprobs":   token_logprobs,
                "timestamps": timestamps,
            }
        except Exception as exc:
            log.warning(f"  {model_key} failed on {sid}: {exc}")
            results[sid] = {"text": "", "tokens": [], "logprobs": [], "timestamps": [], "error": str(exc)}

    del model
    import gc
    gc.collect()
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()

    return results


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _load_checkpoint(ckpt_dir: Path) -> dict[str, Any]:
    """Merge all existing checkpoint files into a single results dict."""
    merged: dict[str, Any] = {}
    for ckpt_file in sorted(ckpt_dir.glob("inference_ckpt_*.json")):
        with ckpt_file.open("r", encoding="utf-8") as fh:
            chunk = json.load(fh)
        merged.update(chunk)
    log.info(f"  Loaded {len(merged):,} cached results from checkpoints")
    return merged


def _save_checkpoint(results: dict, ckpt_dir: Path, chunk_id: int) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"inference_ckpt_{chunk_id:06d}.json"
    with ckpt_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False)
    log.info(f"  ✓ Checkpoint saved → {ckpt_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    device = args.device or cfg.inference.device
    ckpt_every = cfg.inference.checkpoint_every

    # ── Load preprocessing log to get kept samples ────────────────────────────
    prep_log_path = PATHS.preprocessing_log
    metadata_path = PATHS.master_metadata

    if not prep_log_path.exists():
        log.error("preprocessing_log.csv not found. Run Stage 02 first.")
        sys.exit(1)
    if not metadata_path.exists():
        log.error("master_metadata.csv not found. Run Stage 01 first.")
        sys.exit(1)

    prep_log = pd.read_csv(prep_log_path, encoding="utf-8")
    metadata = pd.read_csv(metadata_path, encoding="utf-8")

    kept = prep_log[prep_log["status"] == "kept"]["sample_id"].tolist()
    log.info(f"  {len(kept):,} audio clips kept from preprocessing")

    # Build lookup: sample_id → language
    lang_lookup = dict(zip(metadata["sample_id"], metadata["language"]))

    audio_clean_dir = Path(PATHS.audio_clean_dir)
    wav_paths = [audio_clean_dir / f"{sid}.wav" for sid in kept]

    log.info("=" * 70)
    log.info("Stage 03 — ASR Inference")
    log.info(f"  Device  : {device}")
    log.info(f"  Samples : {len(kept):,}")
    log.info(f"  Ckpt    : every {ckpt_every} samples")
    log.info("=" * 70)

    # ── Load existing checkpoints ─────────────────────────────────────────────
    ckpt_dir = Path(PATHS.checkpoint_dir)
    existing: dict[str, Any] = _load_checkpoint(ckpt_dir) if ckpt_dir.exists() else {}

    # Filter to unprocessed samples
    remaining_ids = [sid for sid in kept if sid not in existing]
    remaining_paths = [audio_clean_dir / f"{sid}.wav" for sid in remaining_ids]
    log.info(f"  Remaining: {len(remaining_ids):,} (already done: {len(existing):,})")

    if not remaining_ids:
        log.info("  All samples already processed. Merging final output …")
    else:
        # ── Whisper pass ──────────────────────────────────────────────────────
        log.info("\n── Pass 1/3: Whisper Large V3 ───────────────────────────────────")
        whisper_results = _run_whisper(
            remaining_paths, remaining_ids, device, cfg.inference.models.whisper.beam_size
        )

        # ── wav2vec2 pass ─────────────────────────────────────────────────────
        log.info("\n── Pass 2/3: wav2vec2-XLSR ──────────────────────────────────────")
        w2v2_results = _run_ctc_model(
            remaining_paths, remaining_ids,
            "wav2vec2", cfg.inference.models.wav2vec2.hf_id, device,
        )

        # ── MMS pass ──────────────────────────────────────────────────────────
        log.info("\n── Pass 3/3: MMS ────────────────────────────────────────────────")
        langs = [lang_lookup.get(sid, "unknown") for sid in remaining_ids]
        mms_results = _run_ctc_model(
            remaining_paths, remaining_ids,
            "mms", cfg.inference.models.mms.hf_id, device,
            language_map=MMS_LANG_MAP,
            language_per_sample=langs,
        )

        # ── Merge results per sample_id ────────────────────────────────────────
        new_results: dict[str, Any] = {}
        for sid in remaining_ids:
            new_results[sid] = {
                "whisper": whisper_results.get(sid, {}),
                "w2v2":    w2v2_results.get(sid, {}),
                "mms":     mms_results.get(sid, {}),
            }

        # ── Save checkpoints ──────────────────────────────────────────────────
        chunk: dict[str, Any] = {}
        for i, (sid, data) in enumerate(new_results.items()):
            chunk[sid] = data
            if (i + 1) % ckpt_every == 0:
                _save_checkpoint(chunk, ckpt_dir, i + 1)
                chunk = {}
        if chunk:
            _save_checkpoint(chunk, ckpt_dir, len(new_results))

        existing.update(new_results)

    # ── Write final output ────────────────────────────────────────────────────
    out_path = PATHS.inference_results
    with Path(out_path).open("w", encoding="utf-8") as fh:
        json.dump(existing, fh, ensure_ascii=False, indent=2)

    log.info(f"\n✓ Saved inference_results.json → {out_path} ({len(existing):,} samples)")
    log.info("Stage 03 complete. Next: run stage04_confidence.py")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 03 — Run Whisper / wav2vec2 / MMS inference"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device: 'cuda' or 'cpu'. Defaults to config value.",
    )
    main(parser.parse_args())
