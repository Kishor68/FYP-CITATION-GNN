import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

# Ensure Windows terminal outputs do not crash on non-ASCII characters
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from src.retrieval.extract_references import process_pdf_document
from src.retrieval.matching import ReferenceMatcher
from src.models.graph_module import analyze_graph_suspicion
from src.models.semantic_module import analyze_semantic_suspicion
from src.integration.fusion import fuse_citation_evidence
from src.phase2.normalizer import get_fitted_normalizer
from src.phase2.normalizer import PercentileScoreNormalizer
from src.phase2.adaptive_weight_learning import load_learned_weights
from src.phase2.confidence import ConfidenceEstimator
from src.utils.json_helpers import save_json
from src.config import (
    PROCESSED_DIR,
    MATCHES_DIR,
    FINAL_OUTPUT_DIR,
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    ADAPTIVE_WEIGHT_CHECKPOINT_PATH,
    ADAPTIVE_WEIGHT_NORMALIZER_PATH,
)


class AnalysisPipeline:
    """Coordinates end-to-end processing pipeline from PDF upload to dashboard results."""

    def __init__(self, alpha: float = DEFAULT_ALPHA, beta: float = DEFAULT_BETA):
        self.alpha = alpha
        self.beta = beta
        self.matcher = ReferenceMatcher()
        self.normalizer = get_fitted_normalizer()
        self.adaptive_normalizer = self._load_adaptive_normalizer()
        self.adaptive_weights = self._load_adaptive_weights()
        self.confidence_estimator = ConfidenceEstimator()

    @staticmethod
    def _load_adaptive_normalizer() -> Optional[PercentileScoreNormalizer]:
        try:
            return PercentileScoreNormalizer.load(ADAPTIVE_WEIGHT_NORMALIZER_PATH)
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
            return None

    @staticmethod
    def _load_adaptive_weights() -> Optional[Dict[str, float]]:
        try:
            return load_learned_weights(ADAPTIVE_WEIGHT_CHECKPOINT_PATH)
        except (FileNotFoundError, KeyError, ValueError):
            return None

    def run_pipeline(
        self,
        pdf_source: Any,
        run_id: str = "RUN_DEMO",
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> Dict[str, Any]:
        """
        Executes full analysis pipeline:
        Stage 1: Ingestion & Bibliography extraction
        Stage 2: OpenAlex matching cascade
        Stage 3: Graph model analysis (Phase 1 - Person 1)
        Stage 4: Semantic model analysis (Phase 1 - Person 2)
        Stage 5: Phase 2 Module 1 (Normalization & Confidence) + Fusion persistence
        """
        def update_progress(msg: str, percent: int):
            if progress_callback:
                progress_callback(msg, percent)

        # STAGE 1: PDF Ingestion & Bibliography extraction
        update_progress("Extracting bibliography and text from PDF...", 10)
        paper_data = process_pdf_document(pdf_source, run_id=run_id)

        # Save processed paper representation
        save_json(paper_data, PROCESSED_DIR / f"{run_id}_paper.json")
        update_progress(f"Extracted {paper_data['total_references_found']} references.", 25)

        # STAGE 2: OpenAlex Reference Matching Cascade
        update_progress("Resolving references via OpenAlex cascade...", 40)
        matched_records = []
        for citation in paper_data["citations"]:
            cid = citation["citation_id"]
            raw_txt = citation["raw_text"]
            ctx = citation["citation_context"]
            match_res = self.matcher.match_reference(cid, raw_txt, ctx)
            matched_records.append(match_res)

        # Save matched records
        save_json(matched_records, MATCHES_DIR / f"{run_id}_matches.json")
        update_progress("OpenAlex reference resolution complete.", 60)

        # STAGE 3: Graph Model Analysis (Person 1)
        update_progress("Running Graph Neural Network structural analysis...", 75)
        graph_outputs = analyze_graph_suspicion(paper_data, matched_records)
        graph_map = {g["citation_id"]: g for g in graph_outputs}

        # STAGE 4: Semantic Model Analysis (Person 2)
        update_progress("Running Semantic alignment & SPECTER2 analysis...", 85)
        semantic_outputs = analyze_semantic_suspicion(paper_data, matched_records)
        semantic_map = {s["citation_id"]: s for s in semantic_outputs}

        # STAGE 5: Phase 2 Module 1 (Normalization & Confidence) + Fusion Persistence
        update_progress("Normalizing scores, estimating confidence, & fusing evidence...", 95)
        if self.normalizer is None:
            self.normalizer = get_fitted_normalizer()

        final_citations = []
        for m_rec in matched_records:
            cid = m_rec["citation_id"]
            g_rec = graph_map.get(cid, {})
            s_rec = semantic_map.get(cid, {})
            conf_info = self.confidence_estimator.estimate_citation_confidence(
                paper_data=paper_data,
                citation_record=m_rec,
                graph_record=g_rec,
                semantic_record=s_rec,
            )
            fused_rec = fuse_citation_evidence(
                m_rec,
                g_rec,
                s_rec,
                self.alpha,
                self.beta,
                normalizer=self.normalizer,
                confidence_info=conf_info,
                adaptive_normalizer=self.adaptive_normalizer,
                adaptive_weights=self.adaptive_weights,
            )
            final_citations.append(fused_rec)

        # Aggregate summary metrics
        total_count = len(final_citations)
        matched_count = sum(1 for c in final_citations if c["match_status"] == "matched")
        avg_risk = round(sum(c["integrity_risk_score"] for c in final_citations) / total_count, 3) if total_count > 0 else 0.0

        valid_semantics = [c["semantic_score"] for c in final_citations if isinstance(c.get("semantic_score"), (float, int))]
        avg_semantic = round(sum(valid_semantics) / len(valid_semantics), 3) if valid_semantics else 0.0

        valid_confs = [c["overall_confidence"] for c in final_citations if isinstance(c.get("overall_confidence"), (float, int))]
        avg_confidence = round(sum(valid_confs) / len(valid_confs), 3) if valid_confs else 0.0
        valid_fusion = [
            c["fusion_score"]
            for c in final_citations
            if isinstance(c.get("fusion_score"), (float, int))
        ]
        avg_fusion_score = (
            round(sum(valid_fusion) / len(valid_fusion), 4)
            if valid_fusion
            else None
        )

        # Print terminal logging for backend verification
        print("\n" + "=" * 80)
        print(" BACKEND PIPELINE INFERENCE OUTPUT & CITATION SCORES ")
        print("=" * 80)
        print(f"Paper Title : {paper_data['paper_title']}")
        print(f"Run ID      : {run_id}")
        print(f"Total Citations Processed: {total_count}")
        print("-" * 80)

        for c in final_citations:
            sem_str = f"{c['semantic_score']:.4f}" if isinstance(c.get("semantic_score"), (float, int)) else "N/A"
            sim_str = f"{c['semantic_similarity']:.4f}" if isinstance(c.get("semantic_similarity"), (float, int)) else "N/A"
            ag_str = f"{c['author_group_score']:.4f}" if isinstance(c.get("author_group_score"), (float, int)) else "N/A"
            cc_str = f"{c['citation_circle_score']:.4f}" if isinstance(c.get("citation_circle_score"), (float, int)) else "N/A"
            amp_str = f"{c['amplification_score']:.4f}" if isinstance(c.get("amplification_score"), (float, int)) else "N/A"
            g_str = f"{c['graph_score']:.4f}" if isinstance(c.get("graph_score"), (float, int)) else "N/A"
            risk_str = f"{c['integrity_risk_score']:.4f}" if isinstance(c.get("integrity_risk_score"), (float, int)) else "0.0000"
            match_score_str = f"{c['match_score']:.2f}" if isinstance(c.get("match_score"), (float, int)) else "0.00"
            conf_str = f"{c['overall_confidence']:.4f} ({c.get('confidence_level', 'N/A')})" if isinstance(c.get("overall_confidence"), (float, int)) else "N/A"
            norm = c.get("normalized_scores", {})
            norm_str = ", ".join(
                f"{k}={norm[k]:.3f}" if isinstance(norm.get(k), (float, int)) else f"{k}=N/A"
                for k in ("S_AG_norm", "S_CC_norm", "S_AMP_norm", "S_WC_norm")
            )
            adaptive_norm = c.get("adaptive_normalized_scores") or {}
            adaptive_norm_str = ", ".join(
                f"{k}={adaptive_norm[k]:.3f}" if isinstance(adaptive_norm.get(k), (float, int)) else f"{k}=N/A"
                for k in ("S_WC_norm", "S_AMP_norm", "S_AG_norm", "S_CC_norm")
            )
            fusion_score_str = (
                f"{c['fusion_score']:.4f}"
                if isinstance(c.get("fusion_score"), (float, int))
                else "N/A"
            )

            print(f"[+] Citation ID: {c['citation_id']}")
            print(f"   Matched Title         : {c['matched_title'] or 'Unmatched'}")
            print(f"   Match Method          : {c['match_method']} (Confidence: {match_score_str})")
            print(f"   SPECTER2 Similarity   : {sim_str}")
            print(f"   Semantic Score        : {sem_str}  (Person 2 SPECTER2 Model)")
            print(f"   Author Group Score    : {ag_str}  (Person 1 GNN)")
            print(f"   Citation Circle Score : {cc_str}  (Person 1 GNN)")
            print(f"   Amplification Score   : {amp_str}  (Person 1 GNN)")
            print(f"   Graph Score           : {g_str}  (Person 1 GNN)")
            print(f"   Normalized (ECDF)     : {norm_str}")
            print(f"   Adaptive Normalized   : {adaptive_norm_str}")
            print(f"   AWLM Fusion Score     : {fusion_score_str}")
            print(f"   Overall Confidence    : {conf_str}")
            print(f"   -> Fused Risk Score   : {risk_str}")
            print("-" * 80)

        print("SUMMARY METRICS:")
        print(f"  Total Extracted Citations : {total_count}")
        print(f"  OpenAlex Matched Count    : {matched_count}")
        print(f"  Average Semantic Score    : {avg_semantic:.4f}")
        print(f"  Average Confidence        : {avg_confidence:.4f}")
        print(f"  Average Fused Risk Score  : {avg_risk:.4f}")
        print(f"  Average AWLM Fusion Score : {avg_fusion_score if avg_fusion_score is not None else 'N/A'}")
        print("=" * 80 + "\n")

        pipeline_result = {
            "run_id": run_id,
            "paper_title": paper_data["paper_title"],
            "abstract": paper_data["abstract"],
            "paper_profile": paper_data.get("paper_profile", {}),
            "summary_metrics": {
                "total_citations": total_count,
                "matched_citations": matched_count,
                "avg_risk_score": avg_risk,
                "avg_semantic_score": avg_semantic,
                "avg_confidence": avg_confidence,
                "avg_adaptive_risk_score": avg_fusion_score,
            },
            "fusion_weights": {"alpha": self.alpha, "beta": self.beta},
            "adaptive_weights": self.adaptive_weights,
            "citations": final_citations,
        }

        # Save final application result
        save_json(pipeline_result, FINAL_OUTPUT_DIR / f"{run_id}_final.json")
        update_progress("Analysis complete!", 100)

        return pipeline_result
