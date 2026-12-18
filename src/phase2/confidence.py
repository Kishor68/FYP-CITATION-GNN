"""
=============================================================================
PHASE 2 - MODULE 1 (TASK 1.3): Multi-Source Confidence Estimation
=============================================================================
Distinguishes between an anomaly score (e.g. S_WC = 0.92) and the reliability
of that score (e.g. C001 confidence=0.95 vs C002 confidence=0.52) using four
complementary uncertainty & reliability signals:

1. Deep Ensemble: Prediction variability across independently trained models
2. MC Dropout: Stochastic prediction variability across T forward passes
3. Reference Matching Confidence: DOI/title/author/year resolution reliability
4. Data Completeness: Presence of abstracts, authors, context, & graph nodes
=============================================================================
"""

import math
import re
from typing import Dict, Any, List, Optional, Tuple

import torch

from src.models.graph_module import GraphManager, extract_7_citation_features
from src.phase2.ensemble import UncertaintyEnsembleManager


DOI_REGEX = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")


def _std_to_confidence(std_val: Optional[float], scale: float = 0.14) -> float:
    """Maps predictive standard deviation in [0, 0.5] smoothly to certainty in (0, 1]."""
    if std_val is None:
        return 0.5
    s = max(0.0, float(std_val))
    return round(float(math.exp(-s / max(scale, 1e-6))), 4)


def _has_authors(container: Dict[str, Any], extra_keys: Tuple[str, ...] = ()) -> bool:
    for key in ("authors", "authorships", "parsed_all_authors", "lead_author", "parsed_author") + extra_keys:
        val = container.get(key)
        if isinstance(val, list) and len(val) > 0:
            return True
        if isinstance(val, str) and val.strip():
            return True
    pp = container.get("paper_profile")
    if isinstance(pp, dict) and isinstance(pp.get("authors"), list) and len(pp["authors"]) > 0:
        return True
    return False


def compute_reference_matching_confidence(citation_record: Dict[str, Any]) -> Tuple[float, List[str]]:
    """
    Evaluates reliability of reference resolution (DOI / OpenAlex / Title / Author / Year).
    Returns (confidence_in_0_1, diagnostic_reasons).
    """
    status = str(citation_record.get("match_status", "unmatched")).lower()
    method = str(citation_record.get("match_method", "unknown")).lower()
    raw_score = float(citation_record.get("match_score") or 0.0)
    raw_text = str(citation_record.get("raw_text") or "")
    competing = int(citation_record.get("competing_candidates_count") or 0)

    if status == "unmatched" or not citation_record.get("matched_openalex_id"):
        if citation_record.get("matched_title"):
            # Synthetic or pre-matched record without OpenAlex ID
            base = max(0.5, min(0.9, raw_score if raw_score > 0 else 0.7))
            return round(base, 4), ["Reference resolved via title metadata without OpenAlex ID."]
        return 0.0, ["Unmatched reference: OpenAlex resolution failed."]

    method_weights = {
        "doi_exact": 1.00,
        "exact_normalized_title": 0.96,
        "title_coauthor_matched": 0.92,
        "title_author_year": 0.90,
        "title_year_matched": 0.86,
        "fuzzy_coauthor_match": 0.82,
        "fuzzy_title_similarity": 0.78,
        "coauthor_title_fallback": 0.74,
        "openalex_fallback": 0.58,
    }
    method_factor = method_weights.get(method, 0.75)
    score_factor = max(0.0, min(1.0, raw_score if raw_score > 0 else method_factor))

    conf = 0.5 * method_factor + 0.5 * (method_factor * score_factor)
    reasons: List[str] = []

    # DOI signal boost
    has_doi = bool(DOI_REGEX.search(raw_text)) or bool(citation_record.get("doi"))
    if has_doi and method in {"doi_exact", "exact_normalized_title", "title_coauthor_matched"}:
        conf += 0.04
        reasons.append(f"Strong reference match ({method}, score={score_factor:.2f}) with DOI signal.")
    else:
        reasons.append(f"Reference resolved via {method} (match_score={score_factor:.2f}).")

    # Year consistency check
    parsed_year = citation_record.get("parsed_year")
    pub_year = citation_record.get("publication_year")
    if parsed_year and pub_year:
        try:
            diff = abs(int(parsed_year) - int(pub_year))
            if diff <= 1:
                conf += 0.03
            elif diff > 2:
                conf -= 0.12
                reasons.append(f"Publication year mismatch (parsed={parsed_year}, OpenAlex={pub_year}).")
        except (TypeError, ValueError):
            pass

    # Ambiguity penalty if multiple candidates competed under fuzzy/fallback resolution
    if competing > 2 and method in {"fuzzy_title_similarity", "openalex_fallback", "coauthor_title_fallback"}:
        conf -= 0.06
        reasons.append(f"Ambiguous candidate pool ({competing} competing OpenAlex matches).")

    if status == "uncertain":
        conf = min(conf, 0.65)
        reasons.append("Match status flagged as uncertain.")

    return round(float(max(0.0, min(1.0, conf))), 4), reasons


def compute_data_completeness(
    paper_data: Dict[str, Any],
    citation_record: Dict[str, Any],
    graph_manager: Optional[GraphManager] = None,
) -> Dict[str, Any]:
    """
    Measures availability of underlying semantic and structural evidence:
      - Citing paper: title (0.10), abstract (0.15), authors (0.10)
      - Cited paper: title (0.10), abstract (0.15, or 0.075 if context-only fallback),
                     authors (0.10), in-text citation context (0.10)
      - Graph info: citing node/degree presence (0.10), cited node/degree presence (0.10)
    Returns dict with scalar completeness in [0, 1], sub-completeness scores, and missing_fields.
    """
    missing: List[str] = []
    score = 0.0

    # 1. Citing paper metadata (0.35 max)
    citing_title = str(paper_data.get("paper_title") or paper_data.get("title") or "").strip()
    if citing_title:
        score += 0.10
    else:
        missing.append("citing_title")

    citing_abs = str(paper_data.get("abstract") or "").strip()
    has_citing_abs = len(citing_abs) >= 30
    if has_citing_abs:
        score += 0.15
    else:
        missing.append("citing_abstract")

    has_citing_auth = _has_authors(paper_data)
    if has_citing_auth:
        score += 0.10
    else:
        missing.append("citing_authors")

    # 2. Cited paper metadata (0.45 max)
    cited_title = str(citation_record.get("matched_title") or citation_record.get("parsed_title") or "").strip()
    if cited_title:
        score += 0.10
    else:
        missing.append("cited_title")

    cited_abs = str(citation_record.get("abstract") or "").strip()
    ctx = str(citation_record.get("citation_context") or "").strip()
    if len(cited_abs) >= 30:
        score += 0.15
        cited_abs_completeness = 1.0
    elif len(ctx) >= 20:
        # Semantic module falls back to citation_context when abstract is missing
        score += 0.075
        cited_abs_completeness = 0.5
        missing.append("cited_abstract")
    else:
        cited_abs_completeness = 0.0
        missing.append("cited_abstract")

    has_cited_auth = _has_authors(citation_record)
    if has_cited_auth:
        score += 0.10
    else:
        missing.append("cited_authors")

    if len(ctx) >= 15 and "not found" not in ctx.lower():
        score += 0.10
    else:
        missing.append("citation_context")

    # 3. Graph information completeness (0.20 max)
    citing_id = str(paper_data.get("matched_openalex_id") or paper_data.get("paper_id") or "")
    cited_id = str(citation_record.get("matched_openalex_id") or citation_record.get("cited_paper_id") or "")

    citing_in_graph = False
    cited_in_graph = False
    if graph_manager is not None:
        citing_in_graph = (citing_id in graph_manager.paper_to_idx) or (citing_id in graph_manager.citation_adj)
        cited_in_graph = (cited_id in graph_manager.paper_to_idx) or (cited_id in graph_manager.citation_adj)

    # Partial graph credit if OpenAlex metadata supplies degree/citation count even outside local 1000-paper subgraph
    if citing_in_graph:
        score += 0.10
        citing_graph_score = 1.0
    elif paper_data.get("total_references_found") or paper_data.get("paper_profile"):
        score += 0.05
        citing_graph_score = 0.5
        missing.append("citing_graph_node")
    else:
        citing_graph_score = 0.0
        missing.append("citing_graph_node")

    if cited_in_graph:
        score += 0.10
        cited_graph_score = 1.0
    elif cited_id and citation_record.get("cited_by_count") is not None:
        score += 0.05
        cited_graph_score = 0.5
        missing.append("cited_graph_node")
    else:
        cited_graph_score = 0.0
        missing.append("cited_graph_node")

    # Sub-completeness factors for per-score confidence
    semantic_completeness = (
        (0.25 if citing_title else 0.0)
        + (0.30 if has_citing_abs else 0.0)
        + (0.15 if cited_title else 0.0)
        + (0.30 * cited_abs_completeness)
    )
    author_completeness = (0.5 if has_citing_auth else 0.0) + (0.5 if has_cited_auth else 0.0)
    graph_completeness = 0.5 * citing_graph_score + 0.5 * cited_graph_score

    return {
        "overall_completeness": round(float(max(0.0, min(1.0, score))), 4),
        "semantic_completeness": round(float(semantic_completeness), 4),
        "author_completeness": round(float(author_completeness), 4),
        "graph_completeness": round(float(graph_completeness), 4),
        "missing_fields": missing,
    }


def _confidence_level(conf: float) -> str:
    if conf >= 0.80:
        return "high"
    if conf >= 0.50:
        return "medium"
    return "low"


class ConfidenceEstimator:
    """
    Combines Deep Ensemble, MC Dropout, Reference Matching Confidence, and
    Data Completeness into calibrated per-signal and overall confidence scores.
    """

    def __init__(
        self,
        ensemble_manager: Optional[UncertaintyEnsembleManager] = None,
        graph_manager: Optional[GraphManager] = None,
        n_mc_passes: int = 20,
    ):
        self.ensemble_manager = ensemble_manager or UncertaintyEnsembleManager.get_instance()
        self.graph_manager = graph_manager or GraphManager.get_instance()
        self.n_mc_passes = n_mc_passes

    def _build_pair_71d(
        self,
        paper_data: Dict[str, Any],
        citation_record: Dict[str, Any],
    ) -> Optional[torch.Tensor]:
        if citation_record.get("match_status") == "unmatched" or not citation_record.get("matched_openalex_id"):
            return None
        mgr = self.graph_manager
        citing_id = str(paper_data.get("matched_openalex_id") or paper_data.get("paper_id") or "CITING_TEMP")
        cited_id = str(citation_record.get("matched_openalex_id") or citation_record.get("cited_paper_id") or "")
        citing_emb = torch.nn.functional.normalize(mgr.get_paper_embedding(citing_id), p=2, dim=-1)
        cited_emb = torch.nn.functional.normalize(mgr.get_paper_embedding(cited_id), p=2, dim=-1)
        feats_7, _ = extract_7_citation_features(mgr, citing_id, cited_id, paper_data, citation_record)
        feats_t = torch.tensor([feats_7], dtype=torch.float, device=mgr.device)
        return torch.cat([citing_emb, cited_emb, feats_t], dim=1)

    def estimate_citation_confidence(
        self,
        paper_data: Dict[str, Any],
        citation_record: Dict[str, Any],
        graph_record: Optional[Dict[str, Any]] = None,
        semantic_record: Optional[Dict[str, Any]] = None,
        pair_71d: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Computes comprehensive confidence metadata for a single citation."""
        graph_record = graph_record or {}
        semantic_record = semantic_record or {}

        # 1. Reference Matching Confidence
        ref_conf, ref_reasons = compute_reference_matching_confidence(citation_record)

        # 2. Data Completeness
        comp_info = compute_data_completeness(
            paper_data, citation_record, graph_manager=self.graph_manager
        )
        data_comp = comp_info["overall_completeness"]

        # 3. Graph Neural Uncertainty (Deep Ensemble + MC Dropout)
        is_matched = (
            citation_record.get("match_status") != "unmatched"
            and bool(citation_record.get("matched_openalex_id"))
        )
        if pair_71d is None and is_matched:
            pair_71d = self._build_pair_71d(paper_data, citation_record)

        if pair_71d is not None:
            g_unc = self.ensemble_manager.predict_graph_uncertainty(
                pair_71d,
                primary_mlp=self.graph_manager.citation_mlp,
                n_mc_passes=self.n_mc_passes,
            )
            g_ens_conf = _std_to_confidence(g_unc["ensemble_std"], scale=0.14)
            g_mc_conf = _std_to_confidence(g_unc["mc_std"], scale=0.14)
        else:
            g_unc = {
                "ensemble_available": False,
                "ensemble_size": 0,
                "ensemble_mean": None,
                "ensemble_std": 0.0,
                "mc_dropout_passes": 0,
                "mc_mean": None,
                "mc_std": 0.0,
            }
            g_ens_conf = 0.0
            g_mc_conf = 0.0

        # 4. Semantic Uncertainty (Deep Ensemble + MC Dropout)
        sem_sim = semantic_record.get("semantic_similarity")
        emb_mc_std = semantic_record.get("semantic_mc_std")
        if sem_sim is not None:
            s_unc = self.ensemble_manager.predict_semantic_uncertainty(
                similarity=float(sem_sim),
                n_mc_passes=self.n_mc_passes,
                embedding_mc_std=float(emb_mc_std) if emb_mc_std is not None else None,
            )
            s_ens_conf = _std_to_confidence(s_unc["ensemble_std"], scale=0.14)
            s_mc_conf = _std_to_confidence(s_unc["mc_std"], scale=0.14)
        else:
            s_unc = {
                "ensemble_available": False,
                "ensemble_size": 0,
                "ensemble_mean": None,
                "ensemble_std": 0.0,
                "mc_dropout_passes": 0,
                "mc_mean": None,
                "mc_std": 0.0,
                "embedding_mc_std": None,
            }
            s_ens_conf = 0.0
            s_mc_conf = 0.0

        # Combine neural uncertainty signals
        active_ens = [c for c, ok in [(g_ens_conf, pair_71d is not None), (s_ens_conf, sem_sim is not None)] if ok]
        active_mc = [c for c, ok in [(g_mc_conf, pair_71d is not None), (s_mc_conf, sem_sim is not None)] if ok]

        deep_ensemble_conf = round(sum(active_ens) / len(active_ens), 4) if active_ens else 0.0
        mc_dropout_conf = round(sum(active_mc) / len(active_mc), 4) if active_mc else 0.0
        model_certainty = 0.5 * deep_ensemble_conf + 0.5 * mc_dropout_conf

        # Per-signal confidences
        conf_ag = round(
            0.45 * ref_conf + 0.45 * comp_info["author_completeness"] + 0.10 * comp_info["graph_completeness"],
            4,
        )
        conf_cc = round(
            0.45 * ref_conf + 0.55 * comp_info["graph_completeness"],
            4,
        )
        conf_amp = round(
            0.40 * (0.5 * g_ens_conf + 0.5 * g_mc_conf)
            + 0.35 * ref_conf
            + 0.25 * comp_info["graph_completeness"],
            4,
        )
        conf_wc = round(
            0.40 * (0.5 * s_ens_conf + 0.5 * s_mc_conf)
            + 0.30 * ref_conf
            + 0.30 * comp_info["semantic_completeness"],
            4,
        )

        # Overall confidence across all 4 techniques
        overall = (
            0.30 * model_certainty
            + 0.35 * ref_conf
            + 0.35 * data_comp
        )
        if not is_matched and sem_sim is None:
            overall = min(overall, 0.25)
        overall = round(float(max(0.0, min(1.0, overall))), 4)

        reasons = list(ref_reasons)
        if comp_info["missing_fields"]:
            reasons.append(
                f"Data completeness {data_comp:.2f}; missing: {', '.join(comp_info['missing_fields'])}."
            )
        else:
            reasons.append(f"Full metadata completeness ({data_comp:.2f}).")

        if active_ens or active_mc:
            reasons.append(
                f"Model certainty: Deep Ensemble={deep_ensemble_conf:.2f} "
                f"(graph_std={g_unc['ensemble_std']:.3f}, sem_std={s_unc['ensemble_std']:.3f}), "
                f"MC Dropout={mc_dropout_conf:.2f} "
                f"(graph_std={g_unc['mc_std']:.3f}, sem_std={s_unc['mc_std']:.3f})."
            )

        return {
            "overall_confidence": overall,
            "confidence_level": _confidence_level(overall),
            "score_confidences": {
                "S_AG": conf_ag,
                "S_CC": conf_cc,
                "S_AMP": conf_amp,
                "S_WC": conf_wc,
            },
            "components": {
                "deep_ensemble_confidence": deep_ensemble_conf,
                "mc_dropout_confidence": mc_dropout_conf,
                "reference_match_confidence": ref_conf,
                "data_completeness": data_comp,
                "graph_ensemble_std": g_unc["ensemble_std"],
                "graph_mc_std": g_unc["mc_std"],
                "semantic_ensemble_std": s_unc["ensemble_std"],
                "semantic_mc_std": s_unc["mc_std"],
                "semantic_completeness": comp_info["semantic_completeness"],
                "author_completeness": comp_info["author_completeness"],
                "graph_completeness": comp_info["graph_completeness"],
            },
            "missing_fields": comp_info["missing_fields"],
            "confidence_reasons": reasons,
        }
