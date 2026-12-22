import math
from typing import Dict, Any, Mapping, Optional
from src.config import DEFAULT_ALPHA, DEFAULT_BETA, get_classification_label
from src.phase2.normalizer import PercentileScoreNormalizer, get_fitted_normalizer
from src.phase2.adaptive_weight_learning import (
    FUSION_FEATURE_ORDER,
    WEIGHT_NAMES,
)


WEIGHT_BY_FUSION_SCORE = dict(zip(FUSION_FEATURE_ORDER, WEIGHT_NAMES))


def compute_fusion_score(
    normalized_scores: Mapping[str, Optional[float]],
    weights: Mapping[str, float],
) -> Dict[str, Any]:
    """
    Compute an AWLM fusion score from normalized evidence scores.

    Missing score keys or None values are excluded. Remaining weights are
    renormalized across available evidence. Invalid present values raise
    ValueError rather than being silently replaced.

    Returns:
        fusion_score: weighted score in [0, 1], or None if no evidence is available
        available_scores: score names that were used
        missing_scores: score names that were unavailable
        renormalized_weights: available weights normalized to sum to one
    """
    if not isinstance(normalized_scores, Mapping):
        raise TypeError("normalized_scores must be a mapping.")
    if not isinstance(weights, Mapping):
        raise TypeError("weights must be a mapping.")

    missing_weight_names = [name for name in WEIGHT_NAMES if name not in weights]
    if missing_weight_names:
        raise ValueError(f"Missing learned weights: {missing_weight_names}")

    validated_weights = {}
    for name in WEIGHT_NAMES:
        value = weights[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Weight '{name}' must be numeric.")
        weight = float(value)
        if not math.isfinite(weight) or weight < 0.0 or weight > 1.0:
            raise ValueError(f"Weight '{name}' must be finite and in [0, 1].")
        validated_weights[name] = weight

    weight_sum = sum(validated_weights.values())
    if not math.isclose(weight_sum, 1.0, rel_tol=1e-3, abs_tol=1e-3):
        raise ValueError(
            f"Learned weights must sum to 1.0; received sum={weight_sum:.12f}."
        )
    validated_weights = {
        name: value / weight_sum
        for name, value in validated_weights.items()
    }

    available = {}
    missing = []
    for score_name in FUSION_FEATURE_ORDER:
        value = normalized_scores.get(score_name)
        if value is None:
            missing.append(score_name)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Normalized score '{score_name}' must be numeric.")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError(f"Normalized score '{score_name}' must be finite.")
        if score < 0.0 or score > 1.0:
            raise ValueError(f"Normalized score '{score_name}' must be in [0, 1].")
        available[score_name] = score

    if not available:
        return {
            "fusion_score": None,
            "available_scores": [],
            "missing_scores": missing,
            "renormalized_weights": {},
        }

    renormalized_weights = {}
    available_weight_total = 0.0
    for score_name in FUSION_FEATURE_ORDER:
        if score_name not in available:
            continue
        weight_name = WEIGHT_BY_FUSION_SCORE[score_name]
        available_weight_total += validated_weights[weight_name]

    if available_weight_total <= 0.0:
        raise ValueError("Available evidence has a total learned weight of zero.")

    weighted_sum = 0.0
    for score_name in FUSION_FEATURE_ORDER:
        if score_name not in available:
            continue
        weight_name = WEIGHT_BY_FUSION_SCORE[score_name]
        renormalized = (
            validated_weights[weight_name] / available_weight_total
        )
        renormalized_weights[weight_name] = round(float(renormalized), 12)
        weighted_sum += available[score_name] * renormalized

    return {
        "fusion_score": round(float(max(0.0, min(1.0, weighted_sum))), 4),
        "available_scores": list(available.keys()),
        "missing_scores": missing,
        "renormalized_weights": renormalized_weights,
    }


def calculate_adaptive_risk(
    normalized_scores: Dict[str, Optional[float]],
    learned_weights: Optional[Dict[str, float]],
) -> Optional[float]:
    """
    Combine four normalized evidence scores using the learned global AWLM weights.

    Missing evidence scores are omitted and the remaining weights are renormalized,
    so an unavailable source does not incorrectly receive a full weight.
    """
    if not learned_weights:
        return None
    return compute_fusion_score(normalized_scores, learned_weights)["fusion_score"]


def calculate_fused_risk(
    graph_score: float,
    semantic_score: Any,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA
) -> float:
    """
    Calculates transparent weighted risk score:
    If semantic_score is None (unmatched), returns graph_score (0.0).
    If graph_score is 0.0 (unintegrated module), relies on active semantic_score.
    When both are present, computes weighted average: alpha * graph + beta * semantic.
    """
    if semantic_score is None:
        return round(float(graph_score), 3)
    s_val = float(semantic_score)
    if graph_score <= 0.0:
        return round(s_val, 3)
    if s_val <= 0.0:
        return round(graph_score, 3)

    total_w = alpha + beta
    if total_w <= 0:
        a_norm, b_norm = 0.5, 0.5
    else:
        a_norm, b_norm = alpha / total_w, beta / total_w

    fused = (a_norm * graph_score) + (b_norm * s_val)
    return round(fused, 3)


def fuse_citation_evidence(
    retrieval_record: Dict[str, Any],
    graph_record: Dict[str, Any],
    semantic_record: Dict[str, Any],
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    normalizer: Optional[PercentileScoreNormalizer] = None,
    confidence_info: Optional[Dict[str, Any]] = None,
    adaptive_normalizer: Optional[PercentileScoreNormalizer] = None,
    adaptive_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Joins retrieval, graph, and semantic records by citation_id, applies Phase 2
    Module 1 percentile normalization and confidence metadata when available,
    and computes the final fused record.
    """
    cid = retrieval_record["citation_id"]

    # Graph Sub-scores (None if unmatched)
    raw_ag = graph_record.get("author_group_score")
    author_group_score = float(raw_ag) if isinstance(raw_ag, (float, int)) else None

    raw_cc = graph_record.get("citation_circle_score")
    citation_circle_score = float(raw_cc) if isinstance(raw_cc, (float, int)) else None

    raw_amp = graph_record.get("amplification_score")
    amplification_score = float(raw_amp) if isinstance(raw_amp, (float, int)) else None

    raw_g = graph_record.get("graph_score")
    g_score = float(raw_g) if isinstance(raw_g, (float, int)) else 0.0

    # Semantic Sub-scores (Person 2 SPECTER2 active backend)
    s_score = semantic_record.get("semantic_score")  # None if unmatched
    weak_citation_score = semantic_record.get("weak_citation_score")  # None if unmatched
    semantic_alignment_score = float(semantic_record.get("semantic_alignment_score", 0.0))

    risk_score = calculate_fused_risk(g_score, s_score, alpha, beta)
    classification = get_classification_label(risk_score)

    # Phase 2 Module 1: Percentile-based ECDF score normalization (using pre-fitted normalizer)
    active_normalizer = normalizer if normalizer is not None else get_fitted_normalizer()
    if active_normalizer is not None and active_normalizer.is_fitted:
        normalized_scores = active_normalizer.transform_record({
            "S_AG": author_group_score,
            "S_CC": citation_circle_score,
            "S_AMP": amplification_score,
            "S_WC": weak_citation_score if weak_citation_score is not None else s_score,
        })
    else:
        normalized_scores = {
            "S_AG_norm": None,
            "S_CC_norm": None,
            "S_AMP_norm": None,
            "S_WC_norm": None,
        }

    fusion_result = None
    fusion_score = None
    if adaptive_weights is not None:
        fusion_result = compute_fusion_score(normalized_scores, adaptive_weights)
        fusion_score = fusion_result["fusion_score"]

    adaptive_risk_score = fusion_score
    if fusion_score is not None:
        risk_score = fusion_score
        classification = get_classification_label(fusion_score)

    # Combine evidence list
    raw_g_ev = graph_record.get("graph_evidence", [])
    if isinstance(raw_g_ev, dict):
        g_ev = []
        for v in raw_g_ev.values():
            if isinstance(v, list):
                g_ev.extend(v)
            elif isinstance(v, str):
                g_ev.append(v)
    elif isinstance(raw_g_ev, list):
        g_ev = raw_g_ev
    else:
        g_ev = []

    s_ev = semantic_record.get("semantic_evidence", [])
    if not isinstance(s_ev, list):
        s_ev = []

    combined_evidence = list(dict.fromkeys(g_ev + s_ev))  # unique preserving order

    explanation = semantic_record.get("reason", "Analysis completed.")

    record = {
        "citation_id": cid,
        "citing_id": retrieval_record.get("citing_id") or retrieval_record.get("citing_paper_id"),
        "cited_id": (
            retrieval_record.get("cited_id")
            or retrieval_record.get("cited_paper_id")
            or retrieval_record.get("matched_openalex_id")
        ),
        "raw_text": retrieval_record.get("raw_text", ""),
        "citation_context": retrieval_record.get("citation_context", ""),
        "matched_openalex_id": retrieval_record.get("matched_openalex_id"),
        "matched_title": retrieval_record.get("matched_title"),
        "publication_year": retrieval_record.get("publication_year"),
        "cited_by_count": retrieval_record.get("cited_by_count", 0),
        "match_method": retrieval_record.get("match_method", "unknown"),
        "match_score": retrieval_record.get("match_score", 0.0),
        "match_status": retrieval_record.get("match_status", "unmatched"),
        "graph_score": g_score,
        "author_group_score": author_group_score,
        "citation_circle_score": citation_circle_score,
        "amplification_score": amplification_score,
        "semantic_score": s_score,
        "weak_citation_score": weak_citation_score,
        "semantic_alignment_score": semantic_alignment_score,
        "semantic_similarity": semantic_record.get("semantic_similarity", 0.0),
        "normalized_scores": normalized_scores,
        "adaptive_normalized_scores": normalized_scores,
        "adaptive_weights": adaptive_weights,
        "adaptive_risk_score": adaptive_risk_score,
        "fusion_score": fusion_score,
        "fusion_result": fusion_result,
        "legacy_integrity_risk_score": calculate_fused_risk(g_score, s_score, alpha, beta),
        "integrity_risk_score": risk_score,
        "classification": classification,
        "explanation": explanation,
        "evidence": combined_evidence,
    }

    if confidence_info is not None:
        record["overall_confidence"] = confidence_info.get("overall_confidence")
        record["confidence_level"] = confidence_info.get("confidence_level")
        record["confidence"] = confidence_info

    return record
