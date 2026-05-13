"""
src/stage09_cluster.py
────────────────────────────────────────────────────────────────────────────────
DSFSI · Series I · Day 1 — Stage 09: Embedding & Clustering
────────────────────────────────────────────────────────────────────────────────
PURPOSE
    Project the dataset into 2D so the structure is visible to humans.

    Steps:
        1. Extract Whisper encoder mean-pooled hidden states for every sample.
        2. Run UMAP  (n_neighbors=30, min_dist=0.1).
        3. Run t-SNE (perplexity=40).
        4. Produce 8 high-resolution PNG plots (4 colorings × 2 projection methods):
            Coloring 1: Language
            Coloring 2: Entropy quartile  (Q1=cleanest … Q4=noisiest)
            Coloring 3: Instability flag  (is_unstable)
            Coloring 4: Speaker ID        (top-50 speakers by count)

    All plots use the "Mankind" colour palette from the protocol:
        navy  #0B2545  /  gold  #B08A4A  /  slate  #4A5568

REQUIRED INPUT
    outputs/inference_results.json  (from Stage 03) — for audio paths
    outputs/entropy_metrics.csv     (from Stage 05) — for entropy quartiles
    outputs/instability_report.csv  (from Stage 06) — for is_unstable flag
    outputs/master_metadata.csv     (from Stage 01) — for language + speaker_id
    outputs/audio_clean/            (from Stage 02) — for raw audio to re-embed

REQUIRED OUTPUT
    outputs/plots/umap_language.png
    outputs/plots/umap_entropy_quartile.png
    outputs/plots/umap_instability.png
    outputs/plots/umap_speaker.png
    outputs/plots/tsne_language.png
    outputs/plots/tsne_entropy_quartile.png
    outputs/plots/tsne_instability.png
    outputs/plots/tsne_speaker.png

HOW TO RUN
    python src/stage09_cluster.py
    python src/stage09_cluster.py --device cpu   # force CPU

CONTEXT FOR HANDOFF
    • Whisper encoder hidden states are extracted by running the encoder only
      (no decoder), then mean-pooling over the time axis.
    • Embeddings are cached to outputs/checkpoints/embeddings.npy so re-running
      skips the expensive encoding step.
    • UMAP and t-SNE are run on the full embedding matrix (all samples at once).
    • Speaker colouring is restricted to the top-50 speakers by utterance count;
      all other speakers are shown in a neutral grey.
    • DPI is controlled by configs/pipeline.yaml → clustering.dpi (default 300).
────────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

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

# ── Mankind palette ────────────────────────────────────────────────────────────
PALETTE = {
    "navy":       "#0B2545",
    "gold":       "#B08A4A",
    "slate":      "#4A5568",
    "accent":     "#E8C547",
    "soft_white": "#F5F5F0",
    "grey":       "#AAAAAA",
}

# ── Categorical colour maps ────────────────────────────────────────────────────
import matplotlib.colors as mcolors

LANGUAGE_COLORS = [
    "#0B2545", "#B08A4A", "#4A5568", "#E8C547", "#C0392B",
    "#2980B9", "#27AE60", "#8E44AD", "#E67E22", "#1ABC9C",
    "#D35400", "#2C3E50", "#F39C12", "#7F8C8D", "#3498DB",
]
ENTROPY_COLORS  = ["#2980B9", "#27AE60", "#E67E22", "#C0392B"]   # Q1=cool Q4=hot
BINARY_COLORS   = {"stable": "#0B2545", "unstable": "#B08A4A"}


# ── Whisper embedding extractor ───────────────────────────────────────────────

def _extract_embeddings(
    sample_ids: list[str],
    audio_clean_dir: Path,
    device: str,
) -> np.ndarray:
    """
    Run Whisper encoder on each WAV and return mean-pooled hidden states.
    Shape: (N, hidden_size).
    """
    import torch
    from transformers import AutoFeatureExtractor, WhisperModel

    log.info("  Loading Whisper encoder for embedding extraction …")
    model_id = cfg.inference.models.whisper.hf_id
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    model = WhisperModel.from_pretrained(model_id).encoder.to(device)
    model.eval()

    embeddings: list[np.ndarray] = []
    import librosa
    from tqdm import tqdm

    for sid in tqdm(sample_ids, desc="Embedding", unit="clip"):
        wav_path = audio_clean_dir / f"{sid}.wav"
        try:
            audio, _ = librosa.load(str(wav_path), sr=16_000, mono=True)
            inputs = fe(audio, sampling_rate=16_000, return_tensors="pt").to(device)
            with torch.no_grad():
                hidden = model(**inputs).last_hidden_state  # (1, T, D)
            emb = hidden.squeeze(0).mean(0).cpu().numpy()   # (D,)
            embeddings.append(emb)
        except Exception as exc:
            log.warning(f"  Embedding failed for {sid}: {exc}")
            if embeddings:
                embeddings.append(np.zeros_like(embeddings[-1]))
            else:
                embeddings.append(np.zeros(1280, dtype=np.float32))

    del model
    import gc; gc.collect()
    if device == "cuda":
        import torch; torch.cuda.empty_cache()

    return np.stack(embeddings, axis=0)   # (N, D)


# ── Dimension reduction ────────────────────────────────────────────────────────

def _run_umap(embeddings: np.ndarray) -> np.ndarray:
    from umap import UMAP
    uc = cfg.clustering.umap
    reducer = UMAP(
        n_neighbors=uc.n_neighbors,
        min_dist=uc.min_dist,
        n_components=uc.n_components,
        random_state=uc.random_state,
    )
    log.info(f"  Running UMAP on {embeddings.shape} …")
    return reducer.fit_transform(embeddings)


def _run_tsne(embeddings: np.ndarray) -> np.ndarray:
    from sklearn.manifold import TSNE
    tc = cfg.clustering.tsne
    reducer = TSNE(
        n_components=tc.n_components,
        perplexity=tc.perplexity,
        random_state=tc.random_state,
    )
    log.info(f"  Running t-SNE on {embeddings.shape} …")
    return reducer.fit_transform(embeddings)


# ── Plotting ──────────────────────────────────────────────────────────────────

def _scatter(
    xy: np.ndarray,
    labels: list,
    unique_labels: list,
    colors: list[str],
    title: str,
    out_path: Path,
    dpi: int,
    label_name: str = "Label",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 9), facecolor=PALETTE["soft_white"])
    ax.set_facecolor(PALETTE["soft_white"])

    color_map = {lbl: colors[i % len(colors)] for i, lbl in enumerate(unique_labels)}

    for lbl in unique_labels:
        mask = [l == lbl for l in labels]
        x = xy[mask, 0]
        y = xy[mask, 1]
        ax.scatter(x, y, c=color_map[lbl], label=str(lbl), alpha=0.65, s=8, linewidths=0)

    ax.set_title(title, fontsize=16, color=PALETTE["navy"], pad=14, fontweight="bold")
    ax.set_xlabel("Dim 1", color=PALETTE["slate"])
    ax.set_ylabel("Dim 2", color=PALETTE["slate"])
    ax.tick_params(colors=PALETTE["slate"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["slate"])

    # Legend — show at most 20 items
    handles, lbl_texts = ax.get_legend_handles_labels()
    if len(handles) > 20:
        handles, lbl_texts = handles[:20], lbl_texts[:20]
    ax.legend(
        handles, lbl_texts,
        title=label_name,
        fontsize=7,
        title_fontsize=8,
        loc="best",
        framealpha=0.8,
        markerscale=2,
    )

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info(f"    Saved → {out_path.name}")


def _plot_four_colorings(
    xy: np.ndarray,
    method_name: str,      # "umap" or "tsne"
    meta_df: pd.DataFrame,
    entr_df: pd.DataFrame,
    instability_df: pd.DataFrame,
    plots_dir: Path,
    dpi: int,
    top_speakers: int,
) -> None:
    # ── Coloring 1: Language ──────────────────────────────────────────────────
    langs = meta_df["language"].tolist()
    unique_langs = sorted(set(langs))
    _scatter(
        xy, langs, unique_langs, LANGUAGE_COLORS,
        f"{method_name.upper()} — Coloured by Language",
        plots_dir / f"{method_name}_language.png",
        dpi, label_name="Language",
    )

    # ── Coloring 2: Entropy Quartile ──────────────────────────────────────────
    mean_entropy = (
        entr_df.groupby("sample_id")["utterance_entropy"]
        .mean()
        .reindex(meta_df["sample_id"])
        .reset_index(drop=True)
    )
    quartiles = pd.qcut(mean_entropy, 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    quartile_labels = quartiles.fillna("Q?").tolist()
    _scatter(
        xy, quartile_labels,
        ["Q1 (low)", "Q2", "Q3", "Q4 (high)", "Q?"],
        ENTROPY_COLORS + [PALETTE["grey"]],
        f"{method_name.upper()} — Coloured by Entropy Quartile",
        plots_dir / f"{method_name}_entropy_quartile.png",
        dpi, label_name="Entropy Quartile",
    )

    # ── Coloring 3: Instability ───────────────────────────────────────────────
    # Any model flagging the sample as unstable → unstable
    unstable_any = (
        instability_df.groupby("sample_id")["is_unstable"]
        .any()
        .reindex(meta_df["sample_id"])
        .fillna(False)
        .reset_index(drop=True)
    )
    stability_labels = ["unstable" if v else "stable" for v in unstable_any]
    _scatter(
        xy, stability_labels,
        ["stable", "unstable"],
        [BINARY_COLORS["stable"], BINARY_COLORS["unstable"]],
        f"{method_name.upper()} — Coloured by Stability Flag",
        plots_dir / f"{method_name}_instability.png",
        dpi, label_name="Stability",
    )

    # ── Coloring 4: Speaker (top-N) ────────────────────────────────────────────
    speaker_counts = meta_df["speaker_id"].value_counts()
    top_spk_set = set(speaker_counts.index[:top_speakers])
    speaker_labels = [
        s if s in top_spk_set else "other"
        for s in meta_df["speaker_id"].tolist()
    ]
    unique_spk = sorted(top_spk_set) + ["other"]
    spk_colors = LANGUAGE_COLORS * (len(unique_spk) // len(LANGUAGE_COLORS) + 1)
    spk_colors[-1] = PALETTE["grey"]   # 'other' → grey
    _scatter(
        xy, speaker_labels, unique_spk, spk_colors,
        f"{method_name.upper()} — Coloured by Speaker (top {top_speakers})",
        plots_dir / f"{method_name}_speaker.png",
        dpi, label_name="Speaker",
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description="Stage 09 — Whisper embeddings + UMAP/t-SNE clustering"
    )
    parser.add_argument("--device", default=cfg.inference.device)
    args = parser.parse_args()

    meta_path   = PATHS.master_metadata
    entr_path   = PATHS.entropy_metrics
    inst_path   = PATHS.instability_report
    audio_dir   = Path(PATHS.audio_clean_dir)
    plots_dir   = Path(PATHS.plots_dir)
    ckpt_dir    = Path(PATHS.checkpoint_dir)
    emb_cache   = ckpt_dir / "embeddings.npy"
    ids_cache   = ckpt_dir / "embedding_ids.txt"

    for p, n in [
        (meta_path, "master_metadata.csv"),
        (entr_path, "entropy_metrics.csv"),
        (inst_path, "instability_report.csv"),
    ]:
        if not Path(p).exists():
            log.error(f"{n} not found. Check previous stages.")
            sys.exit(1)

    log.info("=" * 70)
    log.info("Stage 09 — Embedding & Clustering")
    log.info("=" * 70)

    meta_df = pd.read_csv(meta_path, encoding="utf-8")
    entr_df = pd.read_csv(entr_path, encoding="utf-8")
    inst_df = pd.read_csv(inst_path, encoding="utf-8")

    # Only embed samples that have a cleaned WAV
    kept_ids = [
        sid for sid in meta_df["sample_id"]
        if (audio_dir / f"{sid}.wav").exists()
    ]
    meta_sub = meta_df[meta_df["sample_id"].isin(kept_ids)].reset_index(drop=True)

    log.info(f"  Samples to embed: {len(meta_sub):,}")

    # ── Load or compute embeddings ─────────────────────────────────────────────
    if emb_cache.exists() and ids_cache.exists():
        log.info(f"  Loading cached embeddings from {emb_cache} …")
        embeddings = np.load(str(emb_cache))
        cached_ids = ids_cache.read_text(encoding="utf-8").splitlines()
        # Re-align to meta_sub order
        id_to_idx = {sid: i for i, sid in enumerate(cached_ids)}
        valid_mask = [sid in id_to_idx for sid in meta_sub["sample_id"]]
        meta_sub  = meta_sub[valid_mask].reset_index(drop=True)
        row_idx   = [id_to_idx[sid] for sid in meta_sub["sample_id"]]
        embeddings = embeddings[row_idx]
    else:
        embeddings = _extract_embeddings(
            meta_sub["sample_id"].tolist(), audio_dir, args.device
        )
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(emb_cache), embeddings)
        ids_cache.write_text("\n".join(meta_sub["sample_id"].tolist()), encoding="utf-8")
        log.info(f"  ✓ Embeddings cached → {emb_cache}")

    log.info(f"  Embeddings shape: {embeddings.shape}")

    dpi          = cfg.clustering.dpi
    top_speakers = cfg.clustering.top_speakers
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ── UMAP ──────────────────────────────────────────────────────────────────
    log.info("\n── UMAP ────────────────────────────────────────────────────────────")
    umap_xy = _run_umap(embeddings)
    _plot_four_colorings(
        umap_xy, "umap", meta_sub, entr_df, inst_df, plots_dir, dpi, top_speakers
    )

    # ── t-SNE ─────────────────────────────────────────────────────────────────
    log.info("\n── t-SNE ───────────────────────────────────────────────────────────")
    tsne_xy = _run_tsne(embeddings)
    _plot_four_colorings(
        tsne_xy, "tsne", meta_sub, entr_df, inst_df, plots_dir, dpi, top_speakers
    )

    log.info(f"\n✓ 8 plots saved to {plots_dir}")
    log.info("Stage 09 complete. Day 1 pipeline finished! 🎉")


if __name__ == "__main__":
    main()
