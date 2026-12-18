# Phase 2 – Module 1: Score Normalization & Confidence Estimation

**End-to-End Steps (Input → Processing → Output)**

This document describes the complete workflow implemented for **Phase 2, Module 1**—covering both the **offline calibration pipeline** (performed once on historical Phase 1 outputs) and the **online inference pipeline** (executed whenever a new research paper PDF is analyzed).

---

## 1. Module Inputs

Module 1 consumes the outputs produced by **Phase 1** (Retrieval, Graph Module, and Semantic Module):

### A. Offline Calibration Inputs
1. **Graph Dataset & Features (`GraphCode/`)**:
   - `GraphCode/augmented_citation_features_labeled.csv` (3,870 citation pairs with 7 citation-level graph features and anomaly labels)
   - `GraphCode/papers.csv`, `GraphCode/authors.csv`, `GraphCode/paper_author_edges.csv`, `GraphCode/paper_citation_edges.csv`, `GraphCode/paper_venue_edges.csv`, `GraphCode/paper_field_edges.csv`, `GraphCode/paper_graph_features.csv`
   - Cached SPECTER2 `[CLS]` embeddings (`data/graphcode_specter2_embeddings.npz`, shape `(886, 768)`) for the unique papers in the GraphCode subset
2. **Historical PDF Pipeline Runs**:
   - `data/processed/*_paper.json` (parsed citing paper title, abstract, authors, profile)
   - `data/matches/*_matches.json` (OpenAlex-matched references, match method, match score, citation context)
3. **Weak Citation Dataset**:
   - `data/weak_citation_anomaly_dataset.csv` (3,896 citation pairs with SPECTER2 cosine similarity and `weakly_related` / `normal` labels)

### B. Online Per-PDF Inference Inputs (per citation)
For each citation `cid` extracted from an uploaded PDF, Module 1 receives:
1. **`paper_data`** (from `process_pdf_document` in `src/retrieval/extract_references.py`):
   - `paper_title`, `abstract`, `paper_profile` (authors, venue, DOI, OpenAlex verification), `total_references_found`
2. **`retrieval_record`** (`m_rec` from `ReferenceMatcher.match_reference` in `src/retrieval/matching.py`):
   - `citation_id`, `raw_text`, `citation_context`, `parsed_title`, `parsed_year`, `parsed_all_authors`, `authorships`, `authors`, `matched_openalex_id`, `matched_title`, `publication_year`, `cited_by_count`, `match_method`, `match_score`, `match_status`, `competing_candidates_count`
3. **`graph_record`** (`g_rec` from `analyze_graph_suspicion` in `src/models/graph_module.py`):
   - `author_group_score` ($S_{AG}$), `citation_circle_score` ($S_{CC}$), `amplification_score` ($S_{AMP}$), `graph_score`, `graph_evidence`
4. **`semantic_record`** (`s_rec` from `analyze_semantic_suspicion` in `src/models/semantic_module.py`):
   - `weak_citation_score` ($S_{WC}$), `semantic_score`, `semantic_similarity`, `semantic_mc_mean`, `semantic_mc_std` (from 20-pass SPECTER2 embedding-space MC Dropout), `reason`, `semantic_evidence`

---

## 2. Step-by-Step Offline Calibration (Run Once)

Executed via `python -m src.phase2.score_analysis` (`run_module1_pipeline_setup` in `src/phase2/score_analysis.py`):

### Step 1 — Collect Phase 1 Reference Scores (`collect_phase1_scores`)
1. Scores all 3,870 `GraphCode` citation pairs using the active Phase 1 Graph functions (`compute_author_group_score`, `compute_citation_circle_score`, `compute_amplification_score`) and SPECTER2 `compute_weak_citation_score`.
2. Re-scores deduplicated PDF pipeline citations from `data/processed/*_paper.json` and `data/matches/*_matches.json` using `analyze_graph_suspicion` and `analyze_semantic_suspicion`.
3. Drops any unmatched rows missing one of the four scores and saves **4,022** complete citation records to `data/phase1_scores.csv`.

### Step 2 — Task 1.1: Score Distribution Analysis (`compute_distribution_stats` & `plot_score_histograms`)
1. Computes **count, min, 25th percentile, median (50%), 75th percentile, max, mean, std, skewness, and zero_fraction** for `S_AG`, `S_CC`, `S_AMP`, and `S_WC`:
   - `S_AG`: `min=0.0000`, `25%=0.0000`, `median=0.0000`, `75%=0.0000`, `max=1.0000`, `mean=0.0752`, `std=0.2484`
   - `S_CC`: `min=0.0000`, `25%=0.0000`, `median=0.0000`, `75%=0.0000`, `max=0.8800`, `mean=0.0236`, `std=0.1354`
   - `S_AMP`: `min=0.0309`, `25%=0.0788`, `median=0.1035`, `75%=0.1589`, `max=0.5918`, `mean=0.1223`, `std=0.0611`
   - `S_WC`: `min=0.0525`, `25%=0.3401`, `median=0.5377`, `75%=0.7751`, `max=0.9977`, `mean=0.5523`, `std=0.2486`
2. Saves statistics to `outputs/phase2/phase1_distribution_stats.csv` and `outputs/phase2/phase1_distribution_stats.json`.
3. Generates a 2×2 Seaborn/Matplotlib histogram grid with KDE curves, mean/median markers, and summary boxes at `outputs/phase2/phase1_score_histograms.png`.

### Step 3 — Task 1.2: Fit & Persist the ECDF Normalizer (`PercentileScoreNormalizer`)
1. For each score $S_i \in \{S_{AG}, S_{CC}, S_{AMP}, S_{WC}\}$, computes the strict empirical cumulative distribution function $F_i(u) = \frac{1}{N}\sum_{j=1}^N \mathbb{I}(S_{i,j} < u)$ over unique sorted reference values $u$, anchored cleanly at $(0.0, 0.0)$ and $(1.0, 1.0)$.
   - Zero signals (`0.0`) map to `0.0` (preventing false inflation on sparse graph scores `S_AG` and `S_CC`).
   - Relative ordering is preserved monotonically on $[0, 1]$.
   - Continuous signals (`S_AMP`, `S_WC`) become uniformly distributed on $[0, 1]$ (`mean ≈ 0.50`, `median ≈ 0.50`, `IQR = 0.25–0.75`).
2. Persists the fitted ECDF knots (`x_knots`, `y_knots`, summary stats) to `models/phase2/score_normalizer.json`.
3. Saves the normalized reference table (`outputs/phase2/phase1_scores_normalized.csv`) and raw-vs-normalized comparison plot (`outputs/phase2/phase1_vs_normalized_histograms.png`).

### Step 4 — Task 1.3: Train Deep Ensembles (`train_graph_ensemble` & `train_semantic_ensemble`)
1. **Graph Deep Ensemble** (`models/phase2/graph_ensemble/member_{0..4}.pt` + `ensemble_meta.json`):
   - Trains 5 independently seeded `CitationMLP(71 -> 64 -> Dropout(0.2) -> 32 -> 1)` models on stratified bootstrap resamples of the 3,870-sample `GraphCode` dataset using `BCEWithLogitsLoss(pos_weight=42.0)`.
   - Reproducibility ensured via deterministic `GraphManager._init_rgcn_embeddings` (`torch.manual_seed(42)`).
2. **Semantic Deep Ensemble** (`models/phase2/semantic_ensemble/member_{0..4}.pt` + `ensemble_meta.json`):
   - Trains 5 independently seeded `SemanticRiskMLP(3 -> 32 -> Dropout(0.2) -> 16 -> Dropout(0.2) -> 1)` models on bootstrap resamples of `data/weak_citation_anomaly_dataset.csv` using `[similarity, z_score, similarity^2]` and `BCEWithLogitsLoss(pos_weight=15.22917)`.

---

## 3. Step-by-Step Online Inference Flow (Per Uploaded PDF)

Executed inside `AnalysisPipeline.run_pipeline` (`src/integration/pipeline.py`) after Phase 1 Stages 1–4 complete:

### Step 1 — Load Pre-Fitted Artifacts Once
- `self.normalizer = get_fitted_normalizer()` loads `models/phase2/score_normalizer.json` as a cached singleton (**never refitted on new PDFs**).
- `self.confidence_estimator = ConfidenceEstimator()` loads `UncertaintyEnsembleManager` (the 5 Graph `CitationMLP` members and 5 Semantic `SemanticRiskMLP` members) and `GraphManager`.

### Step 2 — Normalize the Four Phase 1 Scores (`fuse_citation_evidence` → `normalizer.transform_record`)
For each citation:
1. Takes raw `(author_group_score, citation_circle_score, amplification_score, weak_citation_score)`.
2. Interpolates each non-null score against its saved ECDF knots via `np.interp(clamped, x_knots, y_knots)`.
3. Produces `normalized_scores = {"S_AG_norm", "S_CC_norm", "S_AMP_norm", "S_WC_norm"}` (preserving `None` for unmatched citations).

### Step 3 — Estimate Four Confidence Signals (`ConfidenceEstimator.estimate_citation_confidence`)
For each citation:
1. **Reference Matching Confidence (`compute_reference_matching_confidence`)**:
   - Evaluates `match_status`, `match_method` weight (e.g., `doi_exact=1.00`, `exact_normalized_title=0.96`, `fuzzy_title_similarity=0.78`, `openalex_fallback=0.58`, `unmatched=0.0`), `match_score`, DOI presence in `raw_text`, parsed-vs-OpenAlex publication year consistency, and competing OpenAlex candidate ambiguity.
2. **Data Completeness (`compute_data_completeness`)**:
   - Evaluates 9 weighted evidence fields across citing paper (`citing_title` 0.10, `citing_abstract` 0.15, `citing_authors` 0.10), cited paper (`cited_title` 0.10, `cited_abstract` 0.15 or 0.075 context-only fallback, `cited_authors` 0.10, `citation_context` 0.10), and graph nodes (`citing_in_graph` 0.10, `cited_in_graph` 0.10).
   - Computes `overall_completeness`, domain sub-completeness (`semantic_completeness`, `author_completeness`, `graph_completeness`), and `missing_fields`.
3. **Deep Ensemble Uncertainty (`UncertaintyEnsembleManager`)**:
   - **Graph branch**: Evaluates the 71-D pair vector `[citing_emb_32d, cited_emb_32d, feats_7d]` across all 5 `CitationMLP` members in `.eval()` mode → `graph_ensemble_std`.
   - **Semantic branch**: Evaluates `[sim, z, sim^2]` across all 5 `SemanticRiskMLP` members in `.eval()` mode → `semantic_ensemble_std`.
   - Maps standard deviations to certainty in $(0, 1]$ via $\exp(-\sigma / 0.14)$ → `deep_ensemble_confidence`.
4. **MC Dropout Uncertainty (`_mc_dropout_forward` & `compute_embedding_mc_dropout`)**:
   - **Graph branch**: Runs $T = 20$ vectorized stochastic forward passes with `nn.Dropout(0.2)` active on `CitationMLP` → `graph_mc_std`.
   - **Semantic branch**: Combines $T = 20$ stochastic passes on `SemanticRiskMLP` (`Dropout(0.2)`) with `semantic_mc_std` computed in Phase 1 via $T = 20$ `Dropout(0.1)` passes on the 768-D SPECTER2 `[CLS]` embeddings → `semantic_mc_std`.
   - Maps standard deviations via $\exp(-\sigma / 0.14)$ → `mc_dropout_confidence`.

### Step 4 — Aggregate Signal & Overall Confidences
- **Per-score confidences** (`score_confidences`):
  - `S_AG`: `0.45 * ref_conf + 0.45 * author_completeness + 0.10 * graph_completeness`
  - `S_CC`: `0.45 * ref_conf + 0.55 * graph_completeness`
  - `S_AMP`: `0.40 * graph_model_certainty + 0.35 * ref_conf + 0.25 * graph_completeness`
  - `S_WC`: `0.40 * sem_model_certainty + 0.30 * ref_conf + 0.30 * semantic_completeness`
- **Overall confidence**:
  $$\text{overall\_confidence} = 0.30 \cdot \text{model\_certainty} + 0.35 \cdot \text{ref\_conf} + 0.35 \cdot \text{data\_completeness}$$
  (capped at `<= 0.25` if citation is unmatched and has no semantic similarity).
- Assigns `confidence_level`: `"high"` ($\ge 0.80$), `"medium"` ($0.50 \le c < 0.80$), or `"low"` ($< 0.50$).

---

## 4. Module Outputs

### A. Per-Citation JSON Output (`outputs/final/<run_id>_final.json`)
Each citation object in `pipeline_result["citations"]` includes:
```json
{
  "citation_id": "C001",
  "author_group_score": 0.0,
  "citation_circle_score": 0.0,
  "amplification_score": 0.3976,
  "weak_citation_score": 0.8794,
  "normalized_scores": {
    "S_AG_norm": 0.0,
    "S_CC_norm": 0.0,
    "S_AMP_norm": 0.9963,
    "S_WC_norm": 0.8742
  },
  "overall_confidence": 0.8412,
  "confidence_level": "high",
  "confidence": {
    "overall_confidence": 0.8412,
    "confidence_level": "high",
    "score_confidences": {
      "S_AG": 0.86,
      "S_CC": 0.72,
      "S_AMP": 0.81,
      "S_WC": 0.88
    },
    "components": {
      "deep_ensemble_confidence": 0.94,
      "mc_dropout_confidence": 0.91,
      "reference_match_confidence": 0.98,
      "data_completeness": 0.82,
      "graph_ensemble_std": 0.008,
      "graph_mc_std": 0.012,
      "semantic_ensemble_std": 0.004,
      "semantic_mc_std": 0.015,
      "semantic_completeness": 0.85,
      "author_completeness": 1.0,
      "graph_completeness": 0.5
    },
    "missing_fields": ["cited_abstract", "citing_graph_node", "cited_graph_node"],
    "confidence_reasons": ["..."]
  }
}
```
Additionally, `pipeline_result["summary_metrics"]` includes `"avg_confidence"`.

### B. Dashboard UI Output (`app/streamlit_app.py`)
1. **Analysis Overview & Results**:
   - Displays `"Average Confidence"` KPI card.
   - Adds `"Low Confidence (< 0.50)"` filter, `"Confidence (Low -> High)"` sort, and `"Score Display Mode"` selector (`Raw & Normalized (ECDF)`, `Normalized Only (ECDF)`, `Raw Phase 1 Only`).
   - Adds `"Confidence"` column to the Citation Evidence Table.
   - Adds an expandable **"Phase 2 Module 1: Reference Score Distributions & ECDF Normalization"** viewer showing `phase1_distribution_stats.csv` and both histogram plots.
2. **Citation Evidence Detail**:
   - Displays Raw Score, Normalized Score (`Norm`), and Signal Confidence (`Conf`) for each of the four signals.
   - Displays the 5-metric **"Phase 2 Module 1: Confidence & Uncertainty Breakdown"** panel (`Overall Confidence`, `Deep Ensemble Certainty`, `MC Dropout Certainty`, `Ref Match Confidence`, `Data Completeness`), missing fields warning, and confidence reasoning bullets.

---

## 5. Persisted Artifacts & Key Files
- `src/phase2/score_analysis.py` — Phase 1 collection, Task 1.1 stats/histograms, and Module 1 setup CLI
- `src/phase2/normalizer.py` — Task 1.2 ECDF normalizer (`PercentileScoreNormalizer`)
- `src/phase2/ensemble.py` — Task 1.3 Graph & Semantic Deep Ensembles + MC Dropout
- `src/phase2/confidence.py` — Task 1.3 Reference Matching, Data Completeness, & `ConfidenceEstimator`
- `data/phase1_scores.csv` — Collected 4,022 Phase 1 score records
- `outputs/phase2/phase1_distribution_stats.csv` & `.json` — Descriptive distribution statistics
- `outputs/phase2/phase1_score_histograms.png` — Four raw Phase 1 distribution histograms
- `outputs/phase2/phase1_vs_normalized_histograms.png` — Before/after ECDF normalization comparison
- `models/phase2/score_normalizer.json` — Fitted ECDF normalizer artifact
- `models/phase2/graph_ensemble/` & `models/phase2/semantic_ensemble/` — Trained 5-member ensemble checkpoints
- `tests/test_phase2_module1.py` — Unit tests for Tasks 1.1, 1.2, 1.3, and fusion integration
