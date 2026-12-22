"""
=============================================================================
PHASE 2 - MODULE 1 (TASK 1.3): Deep Ensemble & MC Dropout Uncertainty Models
=============================================================================
Implements two neural uncertainty estimation mechanisms for citation scores:
1. Deep Ensemble: M independently trained models (bootstrap + distinct seeds)
   to measure epistemic prediction variability across models.
2. MC Dropout: T stochastic forward passes with Dropout active at inference
   time to measure predictive uncertainty.

Supports both:
- Graph Branch: CitationMLP (71 -> 64 -> Dropout(0.2) -> 32 -> 1)
- Semantic Branch: SemanticRiskMLP (3 -> 32 -> Dropout(0.2) -> 16 -> 1)
  plus fast SPECTER2 embedding-space MC Dropout perturbation.
=============================================================================
"""

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    BASE_DIR,
    GRAPH_ENSEMBLE_DIR,
    SEMANTIC_ENSEMBLE_DIR,
)
from src.models.graph_module import CitationMLP, GraphManager
from src.models.semantic_module import GENUINE_MEAN, GENUINE_STD


class SemanticRiskMLP(nn.Module):
    """
    Lightweight semantic risk classifier with Dropout(0.2) for Deep Ensemble
    and MC Dropout uncertainty estimation on SPECTER2 similarity features.
    Input features: [similarity, z_score, similarity^2]
    """

    def __init__(self, input_dim: int = 3, dropout_p: float = 0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def build_semantic_feature_vector(similarity: float) -> List[float]:
    """Constructs the 3-D normalized feature vector from SPECTER2 cosine similarity."""
    sim = float(np.clip(similarity, -1.0, 1.0))
    z = (GENUINE_MEAN - sim) / max(GENUINE_STD, 1e-6)
    return [sim, z, sim * sim]


def _set_dropout_train_only(module: nn.Module) -> None:
    """Keeps BatchNorm/other layers in eval mode while enabling Dropout layers."""
    module.eval()
    for sub in module.modules():
        if isinstance(sub, nn.Dropout):
            sub.train()


def _mc_dropout_forward(
    model: nn.Module,
    x: torch.Tensor,
    pos_weight: float,
    n_passes: int = 20,
    seed: Optional[int] = None,
) -> Tuple[float, float]:
    """Runs T stochastic MC Dropout passes and returns (mean_prob, std_prob)."""
    if n_passes < 2:
        n_passes = 2
    model.eval()
    _set_dropout_train_only(model)
    log_pw = math.log(max(float(pos_weight), 1e-6))

    probs: List[float] = []
    # Replicate input into a batch of size n_passes for single-shot vectorized MC Dropout
    x_rep = x.repeat(n_passes, 1)
    with torch.no_grad():
        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                logits = model(x_rep)
        else:
            logits = model(x_rep)
        cal_probs = torch.sigmoid(logits - log_pw).detach().cpu().numpy()
    model.eval()

    mean_p = float(np.mean(cal_probs))
    std_p = float(np.std(cal_probs, ddof=1)) if len(cal_probs) > 1 else 0.0
    return mean_p, std_p


def _build_graph_training_tensors() -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds 71-D pair tensors and binary labels from GraphCode dataset."""
    mgr = GraphManager.get_instance()
    graph_code_dir = BASE_DIR / "GraphCode"
    labeled_path = graph_code_dir / "augmented_citation_features_labeled.csv"
    if not labeled_path.exists():
        raise FileNotFoundError(f"GraphCode labeled dataset not found: {labeled_path}")

    df = pd.read_csv(labeled_path)
    tensors: List[torch.Tensor] = []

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
        feats_tensor = torch.tensor([feats_7], dtype=torch.float, device=mgr.device)
        pair_71d = torch.cat([citing_emb, cited_emb, feats_tensor], dim=1)
        tensors.append(pair_71d)

    X = torch.cat(tensors, dim=0).detach()
    y = torch.tensor(df["label"].fillna(0).astype(float).values, dtype=torch.float, device=mgr.device)
    return X, y


def train_graph_ensemble(
    num_members: int = 5,
    epochs: int = 90,
    save_dir: Path = GRAPH_ENSEMBLE_DIR,
) -> Dict[str, Any]:
    """
    Trains an M-member Deep Ensemble of CitationMLP models using stratified
    bootstrap subsampling and independent random seeds.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    X, y = _build_graph_training_tensors()
    indices = np.arange(len(y))
    y_np = y.cpu().numpy()

    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y_np
    )
    train_t = torch.tensor(train_idx, dtype=torch.long, device=X.device)
    test_t = torch.tensor(test_idx, dtype=torch.long, device=X.device)

    num_neg = float((y[train_t] == 0).sum().item())
    num_pos = max(1.0, float((y[train_t] == 1).sum().item()))
    pos_weight = num_neg / num_pos

    member_metrics: List[Dict[str, Any]] = []

    for m in range(num_members):
        seed = 100 + m * 37
        rng = np.random.default_rng(seed)
        # 90% stratified-like bootstrap sample from training indices for diversity
        boot_idx = rng.choice(train_idx, size=len(train_idx), replace=True)
        boot_t = torch.tensor(boot_idx, dtype=torch.long, device=X.device)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = CitationMLP(input_dim=71).to(X.device)

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, dtype=torch.float, device=X.device)
        )
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        for _ in range(epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(X[boot_t])
            loss = criterion(logits, y[boot_t])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            test_logits = model(X[test_t])
            cal_probs = torch.sigmoid(test_logits - math.log(pos_weight)).cpu().numpy()
        y_test = y_np[test_idx]
        preds = (cal_probs >= 0.5).astype(int)
        auc = float(roc_auc_score(y_test, cal_probs))
        f1 = float(f1_score(y_test, preds, zero_division=0))

        ckpt_path = save_dir / f"member_{m}.pt"
        torch.save(model.state_dict(), ckpt_path)
        member_metrics.append({
            "member_id": m,
            "seed": seed,
            "checkpoint": ckpt_path.name,
            "test_roc_auc": round(auc, 4),
            "test_f1": round(f1, 4),
        })

    meta = {
        "model_type": "CitationMLP_DeepEnsemble",
        "input_dim": 71,
        "num_members": num_members,
        "pos_weight": round(pos_weight, 5),
        "epochs": epochs,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "members": member_metrics,
    }
    with open(save_dir / "ensemble_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def train_semantic_ensemble(
    num_members: int = 5,
    epochs: int = 80,
    save_dir: Path = SEMANTIC_ENSEMBLE_DIR,
) -> Dict[str, Any]:
    """
    Trains an M-member Deep Ensemble of SemanticRiskMLP models on
    data/weak_citation_anomaly_dataset.csv for semantic epistemic & MC uncertainty.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = DATA_DIR / "weak_citation_anomaly_dataset.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Weak citation dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path).dropna(subset=["similarity", "label"])
    features = np.array(
        [build_semantic_feature_vector(s) for s in df["similarity"].tolist()],
        dtype=np.float32,
    )
    labels = df["label"].astype(np.float32).to_numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.tensor(features, dtype=torch.float, device=device)
    y = torch.tensor(labels, dtype=torch.float, device=device)

    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=labels
    )
    test_t = torch.tensor(test_idx, dtype=torch.long, device=device)

    num_neg = float((labels[train_idx] == 0).sum())
    num_pos = max(1.0, float((labels[train_idx] == 1).sum()))
    pos_weight = num_neg / num_pos

    member_metrics: List[Dict[str, Any]] = []

    for m in range(num_members):
        seed = 200 + m * 41
        rng = np.random.default_rng(seed)
        boot_idx = rng.choice(train_idx, size=len(train_idx), replace=True)
        boot_t = torch.tensor(boot_idx, dtype=torch.long, device=device)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = SemanticRiskMLP(input_dim=3, dropout_p=0.2).to(device)

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, dtype=torch.float, device=device)
        )
        optimizer = optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)

        for _ in range(epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(X[boot_t])
            loss = criterion(logits, y[boot_t])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            test_logits = model(X[test_t])
            cal_probs = torch.sigmoid(test_logits - math.log(pos_weight)).cpu().numpy()
        y_test = labels[test_idx]
        preds = (cal_probs >= 0.5).astype(int)
        auc = float(roc_auc_score(y_test, cal_probs))
        f1 = float(f1_score(y_test, preds, zero_division=0))

        ckpt_path = save_dir / f"member_{m}.pt"
        torch.save(model.state_dict(), ckpt_path)
        member_metrics.append({
            "member_id": m,
            "seed": seed,
            "checkpoint": ckpt_path.name,
            "test_roc_auc": round(auc, 4),
            "test_f1": round(f1, 4),
        })

    meta = {
        "model_type": "SemanticRiskMLP_DeepEnsemble",
        "input_dim": 3,
        "num_members": num_members,
        "pos_weight": round(pos_weight, 5),
        "epochs": epochs,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "members": member_metrics,
    }
    with open(save_dir / "ensemble_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


class UncertaintyEnsembleManager:
    """
    Loads pre-trained Graph and Semantic Deep Ensembles and performs
    Deep Ensemble + MC Dropout inference for uncertainty estimation.
    """

    _instance: Optional["UncertaintyEnsembleManager"] = None

    def __init__(
        self,
        graph_dir: Path = GRAPH_ENSEMBLE_DIR,
        semantic_dir: Path = SEMANTIC_ENSEMBLE_DIR,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.graph_dir = Path(graph_dir)
        self.semantic_dir = Path(semantic_dir)

        self.graph_models: List[CitationMLP] = []
        self.graph_pos_weight: float = 42.32394

        self.semantic_models: List[SemanticRiskMLP] = []
        self.semantic_pos_weight: float = 15.233

        self._load_ensembles()

    @classmethod
    def get_instance(cls) -> "UncertaintyEnsembleManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def _load_ensembles(self) -> None:
        # Load Graph Ensemble
        graph_meta_path = self.graph_dir / "ensemble_meta.json"
        if graph_meta_path.exists():
            with open(graph_meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.graph_pos_weight = float(meta.get("pos_weight", 42.32394))
            for m_info in meta.get("members", []):
                ckpt = self.graph_dir / m_info["checkpoint"]
                if ckpt.exists():
                    m = CitationMLP(input_dim=71).to(self.device)
                    m.load_state_dict(
                        torch.load(
                            ckpt,
                            map_location=self.device,
                            weights_only=True,
                        )
                    )
                    m.eval()
                    self.graph_models.append(m)

        # Load Semantic Ensemble
        sem_meta_path = self.semantic_dir / "ensemble_meta.json"
        if sem_meta_path.exists():
            with open(sem_meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.semantic_pos_weight = float(meta.get("pos_weight", 15.233))
            for m_info in meta.get("members", []):
                ckpt = self.semantic_dir / m_info["checkpoint"]
                if ckpt.exists():
                    m = SemanticRiskMLP(input_dim=3, dropout_p=0.2).to(self.device)
                    m.load_state_dict(
                        torch.load(
                            ckpt,
                            map_location=self.device,
                            weights_only=True,
                        )
                    )
                    m.eval()
                    self.semantic_models.append(m)

    def predict_graph_uncertainty(
        self,
        pair_71d: torch.Tensor,
        primary_mlp: Optional[CitationMLP] = None,
        n_mc_passes: int = 20,
    ) -> Dict[str, Any]:
        """
        Computes Deep Ensemble mean/std and MC Dropout mean/std for a 71-D graph citation tensor.
        """
        x = pair_71d.to(self.device)
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # 1. Deep Ensemble variability
        ensemble_probs: List[float] = []
        if self.graph_models:
            log_pw = math.log(max(self.graph_pos_weight, 1e-6))
            with torch.no_grad():
                for model in self.graph_models:
                    model.eval()
                    logit = model(x)
                    prob = float(torch.sigmoid(logit - log_pw).item())
                    ensemble_probs.append(prob)
            ens_mean = float(np.mean(ensemble_probs))
            ens_std = float(np.std(ensemble_probs, ddof=1)) if len(ensemble_probs) > 1 else 0.0
        else:
            ens_mean, ens_std = None, 0.0

        # 2. MC Dropout variability on primary CitationMLP (or ensemble member 0)
        mc_model = primary_mlp or (self.graph_models[0] if self.graph_models else None)
        mc_pw = 42.32394 if primary_mlp is not None else self.graph_pos_weight
        if mc_model is not None:
            mc_mean, mc_std = _mc_dropout_forward(
                mc_model, x, pos_weight=mc_pw, n_passes=n_mc_passes
            )
        else:
            mc_mean, mc_std = None, 0.0

        return {
            "ensemble_available": len(self.graph_models) > 1,
            "ensemble_size": len(self.graph_models),
            "ensemble_mean": round(ens_mean, 4) if ens_mean is not None else None,
            "ensemble_std": round(ens_std, 4),
            "mc_dropout_passes": n_mc_passes if mc_model is not None else 0,
            "mc_mean": round(mc_mean, 4) if mc_mean is not None else None,
            "mc_std": round(mc_std, 4),
        }

    def predict_semantic_uncertainty(
        self,
        similarity: Optional[float],
        n_mc_passes: int = 20,
        embedding_mc_std: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Computes Deep Ensemble mean/std and MC Dropout mean/std for semantic similarity.
        Incorporates SPECTER2 embedding-space MC Dropout std when provided.
        """
        if similarity is None:
            return {
                "ensemble_available": len(self.semantic_models) > 1,
                "ensemble_size": len(self.semantic_models),
                "ensemble_mean": None,
                "ensemble_std": 0.0,
                "mc_dropout_passes": 0,
                "mc_mean": None,
                "mc_std": 0.0,
            }

        feat = torch.tensor(
            [build_semantic_feature_vector(float(similarity))],
            dtype=torch.float,
            device=self.device,
        )

        # 1. Deep Ensemble variability
        ensemble_probs: List[float] = []
        if self.semantic_models:
            log_pw = math.log(max(self.semantic_pos_weight, 1e-6))
            with torch.no_grad():
                for model in self.semantic_models:
                    model.eval()
                    logit = model(feat)
                    prob = float(torch.sigmoid(logit - log_pw).item())
                    ensemble_probs.append(prob)
            ens_mean = float(np.mean(ensemble_probs))
            ens_std = float(np.std(ensemble_probs, ddof=1)) if len(ensemble_probs) > 1 else 0.0
        else:
            ens_mean, ens_std = None, 0.0

        # 2. MC Dropout variability
        if self.semantic_models:
            mc_mean, mlp_mc_std = _mc_dropout_forward(
                self.semantic_models[0],
                feat,
                pos_weight=self.semantic_pos_weight,
                n_passes=n_mc_passes,
            )
        else:
            mc_mean, mlp_mc_std = None, 0.0

        if embedding_mc_std is not None:
            combined_mc_std = float(
                math.sqrt(0.5 * (mlp_mc_std ** 2) + 0.5 * (float(embedding_mc_std) ** 2))
            )
        else:
            combined_mc_std = mlp_mc_std

        return {
            "ensemble_available": len(self.semantic_models) > 1,
            "ensemble_size": len(self.semantic_models),
            "ensemble_mean": round(ens_mean, 4) if ens_mean is not None else None,
            "ensemble_std": round(ens_std, 4),
            "mc_dropout_passes": n_mc_passes if self.semantic_models else 0,
            "mc_mean": round(mc_mean, 4) if mc_mean is not None else None,
            "mc_std": round(combined_mc_std, 4),
            "embedding_mc_std": round(float(embedding_mc_std), 4) if embedding_mc_std is not None else None,
        }
