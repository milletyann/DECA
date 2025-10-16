from dataclasses import dataclass
from typing import List, Tuple
import torch

# ------------------------------------------------------------
# 0) Configuration
# ------------------------------------------------------------

@dataclass
class DECAConfig:
    # Data files
    candidates_csv: str
    jobs_csv: str
    applications_csv: str
    
    task: str

    # Metadata: Node types and edge types
    # TODO: compléter avec la version finale du graph model (utile pour les modèles normalement)
    node_types: Tuple[List[str]] = ("candidate", "job", "event")
    edge_types: Tuple[List[Tuple[str, str, str]]] = (
        ("candidate", "has_event", "event"),
        ("job", "has_event", "event"),
        ...
        # à compléter
    )

    # EN DESSOUS: EXEMPLES AU PIF

    # Features dimensions
    # si jamais on fait des features vectors (TODO: voir Julien+Stefania qui voulaient un modèle qui utilise des property graphs et pas un GNN model classique avec NF/EF et AM)
    cand_feat_dim: int = 64
    job_feat_dim: int = 64
    event_feat_dim: int = 64

    # Hidden dimensions
    # TODO: étoffer ces exemples en fonctions des différentes dimensions de chaque bloc de raisonnement
    hidden_dim: int = 128
    fusion_dim: int = 256

    # Loaders/Training
    # TODO: changer ces params par défauts?
    batch_size: int = 32
    num_neighbors: List[int] = [15, 10]
    epochs: int = 20
    lr: float = 1e-3
    
    if torch.backends.mps.is_available():
        device: str = "mps"
    elif torch.cuda.is_available():
        device: str = "cuda"
    else:
        device: str = "cpu"

    # Rule integration weights
    # TODO: voir si on garde l'utilisation des règles comme un pénaliseur supplémentaire pour la loss (plutôt que de les intégrer comme features dans les inputs)
    lambda_rule: float = 0.2  # poids pour le pénaliseur

    # Temporal specifics
    # TODO: étoffer
    time_encoding_dim: int = 32

    # Sequence specifics
    # TODO: étoffer
    max_seq_len: int = 20
    recurrence_hidden_dim: int = 128
