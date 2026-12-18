"""
=============================================================================
PHASE 2 - MODULE 1 (TASK 1.1 & SETUP): Score Distribution Analysis & Fitting
=============================================================================
1. Collects all four Phase 1 scores (S_AG, S_CC, S_AMP, S_WC) into phase1_scores.csv
2. Computes descriptive statistics (min, max, mean, std, median, 25th/75th pct)
3. Generates four distribution histograms via Matplotlib & Seaborn
4. Fits and persists the PercentileScoreNormalizer (ECDF F_i)
5. Trains and persists Graph & Semantic Deep Ensembles for Task 1.3 confidence
=============================================================================
"""

import glob
import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    BASE_DIR,
    DATA_DIR,
    MATCHES_DIR,
    PROCESSED_DIR,
    PHASE1_SCORES_CSV,
    PHASE1_SCORE_COLUMNS,
    PHASE2_OUTPUT_DIR,
    SCORE_NORMALIZER_PATH,
)
from src.models.graph_module import (
    GraphManager,
    analyze_graph_suspicion,
    compute_amplification_score,
    compute_author_group_score,
    compute_citation_circle_score,
)
from src.models.semantic_module import (
    analyze_semantic_suspicion,
    compute_weak_citation_score,
)
from src.phase2.ensemble import train_graph_ensemble, train_semantic_ensemble
from src.phase2.normalizer import PercentileScoreNormalizer, reset_normalizer_cache


SCORE_DISPLAY_NAMES = {
    "S_AG": "Author Group Score (S_AG)",
    "S_CC": "Citation Circle Score (S_CC)",
    "S_AMP": "Amplification Score (S_AMP)",
    "S_WC": "Weak Citation Score (S_WC)",
}

SCORE_COLORS = {
    "S_AG": "#6366F1",
    "S_CC": "#8B5CF6",
    "S_AMP": "#3B82F6",
    "S_WC": "#EF4444",
}


def _collect_graphcode_phase1_rows(
    embeddings_npz: Path = DATA_DIR / "graphcode_specter2_embeddings.npz",
) -> List[Dict[str, Any]]:
    """
    Computes all four Phase 1 scores (S_AG, S_CC, S_AMP, S_WC) for the 3,870
    citation pairs in GraphCode/augmented_citation_features_labeled.csv.
    """
    graph_code_dir = BASE_DIR / "GraphCode"
    labeled_path = graph_code_dir / "augmented_citation_features_labeled.csv"
    if not labeled_path.exists():
        return []

    df = pd.read_csv(labeled_path)
    mgr = GraphManager.get_instance()

    # Load cached SPECTER2 embeddings for GraphCode papers if available
    emb_map: Dict[str, np.ndarray] = {}
    if embeddings_npz.exists():
        npz = np.load(embeddings_npz, allow_pickle=False)
        pids = npz["paper_ids"]
        embs = npz["embeddings"]
        emb_map = {str(pids[i]): embs[i] for i in range(len(pids))}

    papers_path = graph_code_dir / "papers.csv"
    abstract_set = set()
    if papers_path.exists():
        p_df = pd.read_csv(papers_path)
        abstract_set = set(p_df[p_df["abstract"].notna()]["paper_id"].astype(str).tolist())

    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        citing_id = str(row["citing_paper_id"])
        cited_id = str(row["cited_paper_id"])

        citing_emb = torch.nn.functional.normalize(
            mgr.get_paper_embedding(citing_id), p=2, dim=-1
        )
        cited_emb = torch.nn.functional.normalize(
            mgr.get_paper_embedding(cited_id), p=2, dim=-1
        )
        feats_7 = [
            float(row["author_overlap"]),
            float(row["same_venue"]),
            float(row["same_field"]),
            float(math.log1p(float(row["citing_in_degree"]))),
            float(math.log1p(float(row["citing_out_degree"]))),
            float(math.log1p(float(row["cited_in_degree"]))),
            float(math.log1p(float(row["cited_out_degree"]))),
        ]
        feats_t = torch.tensor([feats_7], dtype=torch.float, device=mgr.device)
        pair_71d = torch.cat([citing_emb, cited_emb, feats_t], dim=1)

        citing_auths = [mgr.author_id_to_name.get(a, a) for a in mgr.paper_authors.get(citing_id, set())]
        cited_auths = [mgr.author_id_to_name.get(a, a) for a in mgr.paper_authors.get(cited_id, set())]
        feat_det = {
            "author_overlap": int(row["author_overlap"]),
            "same_venue": int(row["same_venue"]),
            "same_field": int(row["same_field"]),
            "citing_in_degree": float(row["citing_in_degree"]),
            "citing_out_degree": float(row["citing_out_degree"]),
            "cited_in_degree": float(row["cited_in_degree"]),
            "cited_out_degree": float(row["cited_out_degree"]),
            "citing_authors": citing_auths,
            "cited_authors": cited_auths,
            "matched_authors": [],
        }

        s_amp, _ = compute_amplification_score(mgr, pair_71d, feat_det)
        s_ag, _ = compute_author_group_score(mgr, citing_id, cited_id, feat_det)
        s_cc, _ = compute_citation_circle_score(mgr, citing_id, cited_id)

        sim = None
        s_wc = None
        if citing_id in emb_map and cited_id in emb_map:
            sim = float(cosine_similarity(emb_map[citing_id][None, :], emb_map[cited_id][None, :])[0][0])
            s_wc = round(max(0.0, min(1.0, compute_weak_citation_score(sim))), 4)

        rows.append({
            "citation_id": str(row["citation_id"]),
            "source": "graphcode_openalex",
            "citing_id": citing_id,
            "cited_id": cited_id,
            "S_AG": round(float(s_ag), 4),
            "S_CC": round(float(s_cc), 4),
            "S_AMP": round(float(s_amp), 4),
            "S_WC": s_wc,
            "semantic_similarity": round(sim, 4) if sim is not None else None,
            "match_status": "matched",
            "match_method": "openalex_id_exact",
            "match_score": 1.0,
            "has_citing_abstract": citing_id in abstract_set,
            "has_cited_abstract": cited_id in abstract_set,
            "label": int(row["label"]) if pd.notna(row["label"]) else 0,
            "anomaly_type": str(row["anomaly_type"]) if pd.notna(row["anomaly_type"]) else "normal",
        })

    return rows


def _collect_pdf_pipeline_phase1_rows() -> List[Dict[str, Any]]:
    """
    Collects deduplicated citations from processed PDF pipeline runs in
    data/processed/*_paper.json and data/matches/*_matches.json, re-scored with
    current Phase 1 Graph + Semantic modules so every score matches Phase 1 code.
    """
    latest_by_title: Dict[str, tuple] = {}
    for proc_file in sorted(glob.glob(str(PROCESSED_DIR / "*_paper.json"))):
        with open(proc_file, "r", encoding="utf-8") as f:
            paper_data = json.load(f)
        rid = str(paper_data.get("run_id") or Path(proc_file).stem.replace("_paper", ""))
        match_file = MATCHES_DIR / f"{rid}_matches.json"
        if not match_file.exists():
            continue
        with open(match_file, "r", encoding="utf-8") as f:
            matches = json.load(f)
        if not matches:
            continue
        title_key = str(paper_data.get("paper_title") or rid).strip().lower()
        latest_by_title[title_key] = (rid, paper_data, matches)

    rows: List[Dict[str, Any]] = []
    seen_pairs = set()
    for _, (rid, paper_data, matches) in latest_by_title.items():
        g_outs = analyze_graph_suspicion(paper_data, matches)
        s_outs = analyze_semantic_suspicion(paper_data, matches)
        g_map = {g["citation_id"]: g for g in g_outs}
        s_map = {s["citation_id"]: s for s in s_outs}

        for m in matches:
            cid = m["citation_id"]
            if m.get("match_status") == "unmatched" or not m.get("matched_openalex_id"):
                continue
            dedup_key = (str(paper_data.get("paper_title", "")).strip(), str(m.get("raw_text", "")).strip())
            if dedup_key in seen_pairs:
                continue
            seen_pairs.add(dedup_key)

            g = g_map.get(cid, {})
            s = s_map.get(cid, {})
            s_ag = g.get("author_group_score")
            s_cc = g.get("citation_circle_score")
            s_amp = g.get("amplification_score")
            s_wc = s.get("weak_citation_score")
            if any(v is None for v in (s_ag, s_cc, s_amp, s_wc)):
                continue

            rows.append({
                "citation_id": f"{rid}_{cid}",
                "source": "pdf_pipeline",
                "citing_id": str(paper_data.get("matched_openalex_id") or rid),
                "cited_id": str(m.get("matched_openalex_id")),
                "S_AG": round(float(s_ag), 4),
                "S_CC": round(float(s_cc), 4),
                "S_AMP": round(float(s_amp), 4),
                "S_WC": round(float(s_wc), 4),
                "semantic_similarity": s.get("semantic_similarity"),
                "match_status": m.get("match_status", "matched"),
                "match_method": m.get("match_method", "unknown"),
                "match_score": float(m.get("match_score") or 0.0),
                "has_citing_abstract": bool(str(paper_data.get("abstract") or "").strip()),
                "has_cited_abstract": bool(str(m.get("abstract") or "").strip()),
                "label": None,
                "anomaly_type": "pdf_extracted",
            })

    return rows


def collect_phase1_scores(
    output_csv_path: Path = PHASE1_SCORES_CSV,
    include_pdf_runs: bool = True,
) -> pd.DataFrame:
    """
    Collects all four Phase 1 scores (S_AG, S_CC, S_AMP, S_WC) across available
    Phase 1 sources and saves the unified dataset to data/phase1_scores.csv.
    """
    rows = _collect_graphcode_phase1_rows()
    if include_pdf_runs:
        rows.extend(_collect_pdf_pipeline_phase1_rows())

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.dropna(subset=PHASE1_SCORE_COLUMNS).reset_index(drop=True)
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    return df


def compute_distribution_stats(
    df: pd.DataFrame,
    score_cols: Optional[List[str]] = None,
    save_dir: Optional[Path] = PHASE2_OUTPUT_DIR,
) -> pd.DataFrame:
    """
    Calculates Task 1.1 distribution statistics (count, min, 25%, median/50%,
    75%, max, mean, std, skewness, zero_fraction) for each Phase 1 score.
    """
    cols = list(score_cols or PHASE1_SCORE_COLUMNS)
    records = []
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        records.append({
            "score": col,
            "count": int(len(s)),
            "min": round(float(s.min()), 6),
            "25%": round(float(s.quantile(0.25)), 6),
            "median": round(float(s.median()), 6),
            "75%": round(float(s.quantile(0.75)), 6),
            "max": round(float(s.max()), 6),
            "mean": round(float(s.mean()), 6),
            "std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 6),
            "skew": round(float(s.skew()) if len(s) > 2 else 0.0, 6),
            "zero_fraction": round(float((s == 0.0).mean()), 6),
        })

    stats_df = pd.DataFrame(records).set_index("score")
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        stats_df.to_csv(save_dir / "phase1_distribution_stats.csv")
        with open(save_dir / "phase1_distribution_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats_df.to_dict(orient="index"), f, indent=2)
    return stats_df


def plot_score_histograms(
    df: pd.DataFrame,
    score_cols: Optional[List[str]] = None,
    output_path: Path = PHASE2_OUTPUT_DIR / "phase1_score_histograms.png",
) -> Path:
    """
    Generates a 2x2 grid of distribution histograms (with Seaborn & Matplotlib)
    for S_AG, S_CC, S_AMP, and S_WC, annotated with mean, median, and IQR.
    """
    cols = list(score_cols or PHASE1_SCORE_COLUMNS)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    axes_flat = axes.flatten()

    for idx, col in enumerate(cols):
        ax = axes_flat[idx]
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        color = SCORE_COLORS.get(col, "#3B82F6")
        use_kde = s.nunique() > 5 and float(s.std()) > 1e-4

        sns.histplot(
            s,
            bins=25,
            kde=use_kde,
            color=color,
            edgecolor="white",
            alpha=0.82,
            ax=ax,
        )

        mean_v = float(s.mean())
        med_v = float(s.median())
        q25 = float(s.quantile(0.25))
        q75 = float(s.quantile(0.75))
        std_v = float(s.std(ddof=1)) if len(s) > 1 else 0.0

        ax.axvline(mean_v, color="#111827", linestyle="--", linewidth=1.8, label=f"Mean: {mean_v:.3f}")
        ax.axvline(med_v, color="#F59E0B", linestyle="-", linewidth=1.8, label=f"Median: {med_v:.3f}")

        ax.set_title(SCORE_DISPLAY_NAMES.get(col, col), fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Phase 1 Raw Score [0, 1]", fontsize=10)
        ax.set_ylabel("Citation Count", fontsize=10)
        ax.set_xlim(-0.02, 1.02)

        stats_box = (
            f"n={len(s)}\n"
            f"min={s.min():.3f}, max={s.max():.3f}\n"
            f"mean={mean_v:.3f}, std={std_v:.3f}\n"
            f"Q25={q25:.3f}, Q75={q75:.3f}"
        )
        ax.text(
            0.97,
            0.72,
            stats_box,
            transform=ax.transAxes,
            fontsize=8.5,
            va="top",
            ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.92),
        )
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Phase 1 Anomaly Score Distributions (Raw Pre-Normalization)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_normalization_comparison(
    df_norm: pd.DataFrame,
    score_cols: Optional[List[str]] = None,
    output_path: Path = PHASE2_OUTPUT_DIR / "phase1_vs_normalized_histograms.png",
) -> Path:
    """
    Plots raw Phase 1 scores side-by-side against percentile-normalized scores
    S_i^norm = F_i(S_i) to verify scale comparability across signals.
    """
    cols = list(score_cols or PHASE1_SCORE_COLUMNS)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(len(cols), 2, figsize=(13, 3.2 * len(cols)), dpi=150)

    for row_idx, col in enumerate(cols):
        raw_s = pd.to_numeric(df_norm[col], errors="coerce").dropna()
        norm_s = pd.to_numeric(df_norm[f"{col}_norm"], errors="coerce").dropna()
        color = SCORE_COLORS.get(col, "#3B82F6")

        ax_raw = axes[row_idx, 0]
        sns.histplot(raw_s, bins=25, color=color, alpha=0.75, edgecolor="white", ax=ax_raw)
        ax_raw.set_title(f"{col} — Raw Phase 1 (mean={raw_s.mean():.3f}, med={raw_s.median():.3f})", fontweight="bold")
        ax_raw.set_xlim(-0.02, 1.02)
        ax_raw.set_xlabel("Raw Score")

        ax_norm = axes[row_idx, 1]
        sns.histplot(norm_s, bins=25, color="#10B981", alpha=0.80, edgecolor="white", ax=ax_norm)
        ax_norm.set_title(f"{col}_norm = F({col}) — ECDF Normalized (mean={norm_s.mean():.3f}, med={norm_s.median():.3f})", fontweight="bold")
        ax_norm.set_xlim(-0.02, 1.02)
        ax_norm.set_xlabel("Percentile-Normalized Score")

    fig.suptitle(
        "Phase 2 Module 1: Raw Phase 1 Scores vs. ECDF Percentile-Normalized Scores",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_module1_pipeline_setup(train_ensembles: bool = True) -> Dict[str, Any]:
    """
    Executes end-to-end Module 1 calibration:
      1. Collect Phase 1 scores -> data/phase1_scores.csv
      2. Compute Task 1.1 stats & 4 histograms
      3. Fit & persist Task 1.2 PercentileScoreNormalizer -> models/phase2/score_normalizer.json
      4. Train & persist Task 1.3 Graph & Semantic Deep Ensembles
    """
    print("[Module 1] Collecting Phase 1 scores...")
    df = collect_phase1_scores(PHASE1_SCORES_CSV)
    print(f"[Module 1] Collected {len(df)} citation records with all 4 Phase 1 scores.")

    print("\n[Task 1.1] Phase 1 Score Descriptive Statistics (df[scores].describe()):")
    print(df[PHASE1_SCORE_COLUMNS].describe())

    stats_df = compute_distribution_stats(df, PHASE1_SCORE_COLUMNS, PHASE2_OUTPUT_DIR)
    hist_path = plot_score_histograms(df, PHASE1_SCORE_COLUMNS, PHASE2_OUTPUT_DIR / "phase1_score_histograms.png")
    print(f"[Task 1.1] Saved stats and histograms to {PHASE2_OUTPUT_DIR}")

    print("\n[Task 1.2] Fitting Percentile-Based ECDF Normalizer...")
    normalizer = PercentileScoreNormalizer(PHASE1_SCORE_COLUMNS).fit(df)
    norm_path = normalizer.save(SCORE_NORMALIZER_PATH)
    reset_normalizer_cache()

    df_norm = normalizer.transform_dataframe(df)
    df_norm.to_csv(PHASE2_OUTPUT_DIR / "phase1_scores_normalized.csv", index=False)
    comp_path = plot_normalization_comparison(
        df_norm, PHASE1_SCORE_COLUMNS, PHASE2_OUTPUT_DIR / "phase1_vs_normalized_histograms.png"
    )
    print(f"[Task 1.2] Saved fitted ECDF normalizer to {norm_path}")
    print(df_norm[[f"{c}_norm" for c in PHASE1_SCORE_COLUMNS]].describe())

    ensemble_meta = {}
    if train_ensembles:
        print("\n[Task 1.3] Training Graph & Semantic Deep Ensembles...")
        g_meta = train_graph_ensemble(num_members=5, epochs=90)
        s_meta = train_semantic_ensemble(num_members=5, epochs=80)
        ensemble_meta = {"graph_ensemble": g_meta, "semantic_ensemble": s_meta}
        print("[Task 1.3] Deep Ensembles trained and saved successfully.")

    return {
        "n_records": len(df),
        "phase1_scores_csv": str(PHASE1_SCORES_CSV),
        "stats": stats_df.to_dict(orient="index"),
        "histograms_path": str(hist_path),
        "comparison_plot_path": str(comp_path),
        "normalizer_path": str(norm_path),
        "ensemble_meta": ensemble_meta,
    }


if __name__ == "__main__":
    run_module1_pipeline_setup(train_ensembles=True)
