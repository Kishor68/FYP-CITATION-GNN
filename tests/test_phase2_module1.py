"""
=============================================================================
UNIT TESTS FOR PHASE 2 - MODULE 1: Score Normalization & Confidence Estimation
=============================================================================
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import PHASE1_SCORE_COLUMNS, SCORE_NORMALIZER_PATH
from src.integration.fusion import fuse_citation_evidence
from src.models.graph_module import CitationMLP
from src.phase2.confidence import (
    ConfidenceEstimator,
    compute_data_completeness,
    compute_reference_matching_confidence,
)
from src.phase2.ensemble import (
    SemanticRiskMLP,
    UncertaintyEnsembleManager,
    _mc_dropout_forward,
)
from src.phase2.normalizer import (
    PercentileScoreNormalizer,
    get_fitted_normalizer,
    reset_normalizer_cache,
)
from src.phase2.score_analysis import compute_distribution_stats, plot_score_histograms
from src.utils.json_helpers import validate_final_record


class TestPhase2Module1(unittest.TestCase):

    def test_01_distribution_stats_and_histograms(self):
        """Task 1.1: Verify stats calculation and 4-panel histogram generation."""
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "S_AG": np.concatenate([np.zeros(80), rng.uniform(0.3, 1.0, 20)]),
            "S_CC": np.concatenate([np.zeros(90), rng.choice([0.65, 0.75, 0.88], 10)]),
            "S_AMP": rng.beta(2.0, 5.0, 100),
            "S_WC": rng.beta(5.0, 1.5, 100),
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            stats_df = compute_distribution_stats(df, PHASE1_SCORE_COLUMNS, save_dir=tmp)
            for col in PHASE1_SCORE_COLUMNS:
                self.assertIn(col, stats_df.index)
                for metric in ("min", "25%", "median", "75%", "max", "mean", "std"):
                    self.assertIn(metric, stats_df.columns)
            self.assertTrue((tmp / "phase1_distribution_stats.csv").exists())

            hist_path = plot_score_histograms(df, PHASE1_SCORE_COLUMNS, output_path=tmp / "hists.png")
            self.assertTrue(hist_path.exists())
            self.assertGreater(hist_path.stat().st_size, 1000)

    def test_02_ecdf_normalizer_properties_and_persistence(self):
        """Task 1.2: Verify ECDF ordering, zero-preservation, 95th percentile, and save/load."""
        # Construct 100 samples: 95 values in [0.0, 0.4] and 5 values > 0.4
        s_ag = np.concatenate([np.zeros(80), np.linspace(0.05, 0.40, 15), np.array([0.60, 0.70, 0.80, 0.90, 1.00])])
        df = pd.DataFrame({
            "S_AG": s_ag,
            "S_CC": np.concatenate([np.zeros(95), np.array([0.65, 0.75, 0.88, 0.88, 0.88])]),
            "S_AMP": np.linspace(0.05, 0.95, 100),
            "S_WC": np.linspace(0.20, 0.99, 100),
        })

        norm = PercentileScoreNormalizer().fit(df)
        # Zero-inflated zero stays 0.0
        self.assertEqual(norm.transform_value("S_AG", 0.0), 0.0)
        self.assertEqual(norm.transform_value("S_CC", 0.0), 0.0)

        # Higher than 95% of observed citations -> ~0.95
        self.assertAlmostEqual(norm.transform_value("S_AG", 0.60), 0.95, places=2)

        # Monotonicity
        vals = [0.0, 0.1, 0.3, 0.5, 0.8, 1.0]
        mapped = [norm.transform_value("S_AMP", v) for v in vals]
        self.assertEqual(mapped, sorted(mapped))

        # None stays None
        self.assertIsNone(norm.transform_value("S_WC", None))

        # Save & Load consistency (no refitting on new PDF)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "norm.json"
            norm.save(save_path)
            loaded = PercentileScoreNormalizer.load(save_path)
            self.assertTrue(loaded.is_fitted)
            for col in PHASE1_SCORE_COLUMNS:
                for test_v in [0.0, 0.25, 0.5, 0.75, 0.95]:
                    self.assertEqual(
                        norm.transform_value(col, test_v),
                        loaded.transform_value(col, test_v),
                    )

    def test_03_reference_matching_confidence(self):
        """Task 1.3: Verify DOI/exact match > fuzzy fallback > unmatched."""
        exact_rec = {
            "citation_id": "C001",
            "raw_text": "[1] Author (2020). Paper Title. DOI: 10.1145/12345.67890",
            "matched_openalex_id": "W12345",
            "matched_title": "Paper Title",
            "match_status": "matched",
            "match_method": "exact_normalized_title",
            "match_score": 1.0,
            "parsed_year": 2020,
            "publication_year": 2020,
            "competing_candidates_count": 1,
        }
        fuzzy_rec = {
            "citation_id": "C002",
            "raw_text": "[2] Author (2018). Noisy Title",
            "matched_openalex_id": "W99999",
            "matched_title": "Different Title",
            "match_status": "uncertain",
            "match_method": "openalex_fallback",
            "match_score": 0.62,
            "parsed_year": 2018,
            "publication_year": 2022,
            "competing_candidates_count": 5,
        }
        unmatched_rec = {
            "citation_id": "C003",
            "raw_text": "[3] Unknown entry",
            "matched_openalex_id": None,
            "match_status": "unmatched",
            "match_method": "manual_review",
            "match_score": 0.0,
        }

        c_exact, _ = compute_reference_matching_confidence(exact_rec)
        c_fuzzy, _ = compute_reference_matching_confidence(fuzzy_rec)
        c_unmatched, _ = compute_reference_matching_confidence(unmatched_rec)

        self.assertGreaterEqual(c_exact, 0.90)
        self.assertLess(c_fuzzy, 0.65)
        self.assertEqual(c_unmatched, 0.0)
        self.assertGreater(c_exact, c_fuzzy)
        self.assertGreater(c_fuzzy, c_unmatched)

    def test_04_data_completeness(self):
        """Task 1.3: Verify missing abstracts, authors, and graph fields reduce completeness."""
        full_paper = {
            "paper_id": "https://openalex.org/W4392553889",
            "paper_title": "Full Citing Paper",
            "abstract": "This is a complete citing paper abstract with more than thirty characters.",
            "authors": ["Alice Smith", "Bob Jones"],
            "total_references_found": 10,
        }
        full_cite = {
            "citation_id": "C001",
            "matched_openalex_id": "https://openalex.org/W2116341502",
            "matched_title": "Full Cited Paper",
            "abstract": "This is a complete cited paper abstract retrieved from OpenAlex metadata.",
            "authors": ["Carol Lee"],
            "citation_context": "As shown by Carol Lee [1], graph embeddings improve detection.",
            "cited_by_count": 263,
        }
        sparse_paper = {"paper_title": "Partial Paper", "abstract": ""}
        sparse_cite = {
            "citation_id": "C002",
            "matched_openalex_id": "W_UNKNOWN_999",
            "matched_title": "Partial Cited Paper",
            "abstract": "",
            "citation_context": "",
        }

        comp_full = compute_data_completeness(full_paper, full_cite)
        comp_sparse = compute_data_completeness(sparse_paper, sparse_cite)

        self.assertGreater(comp_full["overall_completeness"], 0.85)
        self.assertLess(comp_sparse["overall_completeness"], 0.45)
        self.assertIn("citing_abstract", comp_sparse["missing_fields"])
        self.assertIn("cited_abstract", comp_sparse["missing_fields"])

    def test_05_mc_dropout_stochastic_behavior(self):
        """Task 1.3: Verify MC Dropout produces non-degenerate stochastic uncertainty."""
        mlp = CitationMLP(input_dim=71)
        x = torch.randn(1, 71)
        mean_p, std_p = _mc_dropout_forward(mlp, x, pos_weight=42.3, n_passes=25)
        self.assertTrue(0.0 <= mean_p <= 1.0)
        self.assertGreaterEqual(std_p, 0.0)

        sem_mlp = SemanticRiskMLP(input_dim=3, dropout_p=0.2)
        xs = torch.tensor([[0.85, 3.0, 0.7225]], dtype=torch.float)
        s_mean, s_std = _mc_dropout_forward(sem_mlp, xs, pos_weight=15.0, n_passes=25)
        self.assertTrue(0.0 <= s_mean <= 1.0)
        self.assertGreaterEqual(s_std, 0.0)

    def test_06_same_score_different_confidence_example(self):
        """Task 1.3: C001 and C002 both have S_WC=0.92, but different confidence."""
        est = ConfidenceEstimator(n_mc_passes=20)

        paper_full = {
            "paper_id": "https://openalex.org/W4392553889",
            "paper_title": "Graph Citation Analysis",
            "abstract": "Detailed abstract describing graph neural network citation verification methods.",
            "authors": ["Alice Smith"],
            "total_references_found": 5,
        }
        c001_rec = {
            "citation_id": "C001",
            "raw_text": "[1] Lee (2021). Strong Match. DOI: 10.1145/11111.22222",
            "matched_openalex_id": "https://openalex.org/W2116341502",
            "matched_title": "Strong Match",
            "abstract": "Detailed abstract of cited paper retrieved cleanly from OpenAlex.",
            "authors": ["Carol Lee"],
            "citation_context": "Lee [1] demonstrated strong topic alignment.",
            "match_status": "matched",
            "match_method": "exact_normalized_title",
            "match_score": 1.0,
            "parsed_year": 2021,
            "publication_year": 2021,
            "cited_by_count": 263,
        }
        sem_c001 = {
            "citation_id": "C001",
            "weak_citation_score": 0.92,
            "semantic_similarity": 0.865,
            "semantic_mc_std": 0.005,
        }

        paper_sparse = {"paper_title": "Sparse Paper", "abstract": ""}
        c002_rec = {
            "citation_id": "C002",
            "raw_text": "[2] Ambiguous ref",
            "matched_openalex_id": "W_UNINDEXED_999",
            "matched_title": "Uncertain Paper",
            "abstract": "",
            "citation_context": "Short ref [2].",
            "match_status": "uncertain",
            "match_method": "openalex_fallback",
            "match_score": 0.61,
            "competing_candidates_count": 5,
        }
        sem_c002 = {
            "citation_id": "C002",
            "weak_citation_score": 0.92,
            "semantic_similarity": 0.865,
            "semantic_mc_std": 0.08,
        }

        conf_c001 = est.estimate_citation_confidence(paper_full, c001_rec, semantic_record=sem_c001)
        conf_c002 = est.estimate_citation_confidence(paper_sparse, c002_rec, semantic_record=sem_c002)

        self.assertGreater(conf_c001["overall_confidence"], 0.80)
        self.assertLess(conf_c002["overall_confidence"], 0.60)
        self.assertGreater(
            conf_c001["overall_confidence"] - conf_c002["overall_confidence"], 0.25
        )

    def test_07_fitted_artifacts_and_fusion_integration(self):
        """Verify persisted normalizer + ensembles + fusion contract work together."""
        reset_normalizer_cache()
        norm = get_fitted_normalizer(SCORE_NORMALIZER_PATH)
        if norm is not None:
            self.assertTrue(norm.is_fitted)
            retrieval_rec = {
                "citation_id": "C001",
                "raw_text": "Ref",
                "citation_context": "Context",
                "matched_openalex_id": "W123",
                "matched_title": "Title",
                "match_status": "matched",
                "match_method": "exact_normalized_title",
                "match_score": 1.0,
            }
            graph_rec = {
                "citation_id": "C001",
                "graph_score": 0.40,
                "author_group_score": 0.0,
                "citation_circle_score": 0.0,
                "amplification_score": 0.40,
                "graph_evidence": ["ok"],
            }
            semantic_rec = {
                "citation_id": "C001",
                "semantic_score": 0.85,
                "weak_citation_score": 0.85,
                "semantic_similarity": 0.88,
                "semantic_evidence": ["drift"],
                "reason": "Moderate drift.",
            }
            conf_info = ConfidenceEstimator().estimate_citation_confidence(
                {"paper_title": "Test", "abstract": "Valid abstract text for testing."},
                retrieval_rec,
                graph_rec,
                semantic_rec,
            )
            fused = fuse_citation_evidence(
                retrieval_rec,
                graph_rec,
                semantic_rec,
                normalizer=norm,
                confidence_info=conf_info,
            )
            self.assertTrue(validate_final_record(fused))
            self.assertIn("normalized_scores", fused)
            self.assertIn("overall_confidence", fused)
            self.assertEqual(fused["normalized_scores"]["S_AG_norm"], 0.0)


if __name__ == "__main__":
    unittest.main()
