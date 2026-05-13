# Entropy-Aware ASR Dataset Analytics

**DSFSI First Batch Protocol · Series I · Day 1**

> *An investigation into whether smaller, entropy-filtered ASR datasets can outperform larger noisy corpora in low-resource multilingual African speech recognition.*

---

## Research Hypothesis

> Smaller, high-quality, entropy-filtered ASR datasets may outperform larger noisy multilingual datasets in African low-resource speech recognition systems.

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. Run the full Day 1 pipeline
python run_pipeline.py

# 3. Resume from a specific stage
python run_pipeline.py --start 5

# 4. Custom alpha/beta for Shannon scoring
python run_pipeline.py --start 7 --end 7 --alpha 1.5 --beta 0.8
```

---

## Pipeline Overview

| Stage | Script | Input | Output | Description |
|---|---|---|---|---|
| 01 | `stage01_load.py` | HuggingFace Hub | `master_metadata.csv` | Download & index dataset |
| 02 | `stage02_preprocess.py` | `master_metadata.csv` | `audio_clean/`, `preprocessing_log.csv` | 16 kHz mono peak-norm |
| 03 | `stage03_inference.py` | `audio_clean/` | `inference_results.json` | Whisper + wav2vec2 + MMS |
| 04 | `stage04_confidence.py` | `inference_results.json` | `token_confidence.csv` | Per-token confidence stats |
| 05 | `stage05_entropy.py` | `inference_results.json` | `entropy_metrics.csv` | Shannon entropy per utterance |
| 06 | `stage06_stability.py` | `inference_results.json` | `instability_report.csv` | Timestamp drift, repeats, lang mismatch, WER |
| 07 | `stage07_rank.py` | confidence + entropy | `ranked_samples.csv` | S(d) = α·C − β·H ranking |
| 08 | `stage08_subsets.py` | `ranked_samples.csv` | `shannon_90/70/50.csv` + `subsets/` | Quality-filtered subsets |
| 09 | `stage09_cluster.py` | embeddings + metadata | `plots/*.png` (8 files) | UMAP / t-SNE visualisation |

---

## Repository Layout

```
Entropy-Aware ASR Dataset Analytics/
├── run_pipeline.py          ← Full orchestrator
├── requirements.txt
├── configs/
│   ├── pipeline.yaml        ← All tunable parameters
│   └── load.py              ← Config loader (dot-access API)
├── src/
│   ├── stage01_load.py
│   ├── stage02_preprocess.py
│   ├── stage03_inference.py
│   ├── stage04_confidence.py
│   ├── stage05_entropy.py
│   ├── stage06_stability.py
│   ├── stage07_rank.py
│   ├── stage08_subsets.py
│   └── stage09_cluster.py
├── Data/
│   └── raw/
│       └── ASR_WORK.pdf     ← Source protocol document
└── outputs/                 ← All generated artifacts (git-ignored)
    ├── audio_clean/
    ├── checkpoints/
    ├── subsets/
    │   ├── shannon_90/
    │   ├── shannon_70/
    │   └── shannon_50/
    └── plots/
```

---

## Configuration

All pipeline parameters live in `configs/pipeline.yaml`.  Key settings:

| Parameter | Default | Effect |
|---|---|---|
| `dataset.hf_repo` | `dsfsi-anv/za-african-next-voices` | HuggingFace dataset ID |
| `audio.sample_rate` | `16000` | Resampling target |
| `inference.device` | `cuda` | GPU or CPU |
| `ranking.alpha` | `1.0` | Confidence weight in S(d) |
| `ranking.beta` | `1.0` | Entropy weight in S(d) |
| `subsets.thresholds` | `[0.90, 0.70, 0.50]` | Subset percentages |
| `clustering.dpi` | `300` | Plot resolution |

---

## Models

| Model | HF ID | Architecture |
|---|---|---|
| Whisper Large V3 | `openai/whisper-large-v3` | Encoder–Decoder |
| wav2vec2 XLSR-53 | `facebook/wav2vec2-large-xlsr-53` | CTC |
| MMS | `facebook/mms-1b-all` | CTC (massively multilingual) |

---

## Day 1 Deliverables

| Artifact | Stage | Description |
|---|---|---|
| `master_metadata.csv` | 01 | Dataset index (6 fields per utterance) |
| `audio_clean/` | 02 | Normalized WAV files |
| `preprocessing_log.csv` | 02 | Kept / rejected decisions |
| `inference_results.json` | 03 | Transcriptions + logprobs + timestamps |
| `token_confidence.csv` | 04 | mean/min/var confidence per (sample, model) |
| `entropy_metrics.csv` | 05 | Shannon entropy stats per (sample, model) |
| `instability_report.csv` | 06 | Drift, repeats, lang mismatch, WER/CER |
| `ranked_samples.csv` | 07 | All utterances ranked by S_mean |
| `shannon_90/70/50.csv` | 08 | Quality subsets (CSV + HF format) |
| `plots/*.png` (8 files) | 09 | UMAP + t-SNE visualisations |

---

## Day 2 (Series II — Out of Scope for Day 1)

Fine-tuning on Shannon Speech Subsets and downstream WER evaluation will be defined in a separate protocol document.

---

## Reference

Protocol document: `Data/raw/ASR_WORK.pdf`  
Dataset: [dsfsi-anv/za-african-next-voices](https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices)  
Organisation: DSFSI
