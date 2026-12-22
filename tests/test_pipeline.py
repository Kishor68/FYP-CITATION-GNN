import unittest
import json
from pathlib import Path
from src.retrieval.paper_lookup import normalize_title, parse_reference_fields
from src.retrieval.extract_references import split_references, isolate_bibliography
from src.integration.fusion import (
    calculate_fused_risk,
    calculate_adaptive_risk,
    fuse_citation_evidence,
    compute_fusion_score,
)
from src.config import get_classification_label
from src.models.graph_module import analyze_graph_suspicion
from src.models.semantic_module import analyze_semantic_suspicion
from src.utils.json_helpers import validate_final_record

class TestPipelineComponents(unittest.TestCase):
    def test_compute_fusion_score_illustrative_case(self):
        scores = {
            "S_WC_norm": 0.80,
            "S_AMP_norm": 0.60,
            "S_AG_norm": 0.40,
            "S_CC_norm": 0.70,
        }
        weights = {
            "semantic": 0.5339,
            "amplification": 0.0881,
            "author_group": 0.0995,
            "citation_circle": 0.2784,
        }
        result = compute_fusion_score(scores, weights)
        self.assertAlmostEqual(result["fusion_score"], 0.7147, places=3)
        self.assertEqual(result["available_scores"], [
            "S_WC_norm",
            "S_AMP_norm",
            "S_AG_norm",
            "S_CC_norm",
        ])

    def test_compute_fusion_score_missing_values(self):
        scores = {
            "S_WC_norm": 0.80,
            "S_AMP_norm": None,
            "S_AG_norm": 0.40,
            "S_CC_norm": None,
        }
        weights = {
            "semantic": 0.5339,
            "amplification": 0.0881,
            "author_group": 0.0995,
            "citation_circle": 0.2784,
        }
        result = compute_fusion_score(scores, weights)
        available_total = sum(result["renormalized_weights"].values())
        self.assertAlmostEqual(result["renormalized_weights"]["semantic"], 0.8428, places=3)
        self.assertAlmostEqual(result["fusion_score"], 0.7371, places=3)
        self.assertAlmostEqual(available_total, 1.0, places=9)
        self.assertEqual(result["missing_scores"], ["S_AMP_norm", "S_CC_norm"])

    def test_compute_fusion_score_all_missing(self):
        result = compute_fusion_score(
            {"S_WC_norm": None, "S_AMP_norm": None,
             "S_AG_norm": None, "S_CC_norm": None},
            {
                "semantic": 0.25,
                "amplification": 0.25,
                "author_group": 0.25,
                "citation_circle": 0.25,
            },
        )
        self.assertIsNone(result["fusion_score"])
        self.assertEqual(len(result["missing_scores"]), 4)

    def test_compute_fusion_score_rejects_invalid_values(self):
        weights = {
            "semantic": 0.25,
            "amplification": 0.25,
            "author_group": 0.25,
            "citation_circle": 0.25,
        }
        for invalid in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compute_fusion_score({"S_WC_norm": invalid}, weights)

    def test_adaptive_risk_calculation(self):
        normalized = {
            "S_WC_norm": 0.8,
            "S_AMP_norm": 0.2,
            "S_AG_norm": 0.4,
            "S_CC_norm": 0.6,
        }
        weights = {
            "semantic": 0.50,
            "amplification": 0.10,
            "author_group": 0.20,
            "citation_circle": 0.20,
        }
        score = calculate_adaptive_risk(normalized, weights)
        self.assertEqual(score, 0.62)


    def test_normalize_title(self):
        title = "Graph Neural Networks: A Review (2020)!"
        norm = normalize_title(title)
        self.assertEqual(norm, "graph neural networks a review 2020")

    def test_parse_reference_fields(self):
        ref = "[1] Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR."
        parsed = parse_reference_fields(ref)
        self.assertEqual(parsed["year"], 2017)
        self.assertEqual(parsed["lead_author"], "Kipf")

    def test_fusion_calculation(self):
        # alpha=0.5, beta=0.5
        score = calculate_fused_risk(0.80, 0.60, alpha=0.5, beta=0.5)
        self.assertEqual(score, 0.70)
        label = get_classification_label(score)
        self.assertEqual(label, "suspicious")

        # Valid score test
        v_score = calculate_fused_risk(0.20, 0.30, alpha=0.5, beta=0.5)
        self.assertEqual(v_score, 0.25)
        self.assertEqual(get_classification_label(v_score), "valid")

    def test_model_placeholders(self):
        paper_data = {"paper_title": "Test Paper"}
        matched = [{"citation_id": "C001", "raw_text": "Ref text"}]
        
        g_out = analyze_graph_suspicion(paper_data, matched)
        self.assertEqual(len(g_out), 1)
        self.assertIn("graph_score", g_out[0])
        
        s_out = analyze_semantic_suspicion(paper_data, matched)
        self.assertEqual(len(s_out), 1)
        self.assertIn("semantic_score", s_out[0])

    def test_fused_record_contract(self):
        retrieval_rec = {
            "citation_id": "C001",
            "raw_text": "Test Ref",
            "citation_context": "Context text",
            "matched_openalex_id": "W12345",
            "matched_title": "Matched Paper Title",
            "match_status": "matched",
            "match_method": "exact_normalized_title",
            "match_score": 1.0,
        }
        graph_rec = {"citation_id": "C001", "graph_score": 0.8, "graph_evidence": ["anomaly"]}
        semantic_rec = {"citation_id": "C001", "semantic_score": 0.7, "semantic_evidence": ["drift"], "reason": "Topic drift."}
        
        fused = fuse_citation_evidence(retrieval_rec, graph_rec, semantic_rec)
        self.assertTrue(validate_final_record(fused))
        self.assertEqual(fused["integrity_risk_score"], 0.75)
        self.assertEqual(fused["classification"], "suspicious")

if __name__ == "__main__":
    unittest.main()
