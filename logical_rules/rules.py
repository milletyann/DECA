from torch import Tensor

# avec PyTorch Geometric
from torch_geometric.data import HeteroData

# ------------------------------------------------------------
# 6) Rule integration
# ------------------------------------------------------------

def rule_feature_augmentation(data: HeteroData) -> None:
    """
    Pour créer des features issues des règles minées
    """
    # TODO: Écrire cette partie
    pass

def rule_regularizer() -> Tensor:
    """
    Ajouter des pénalités dans la loss pour les prédictions qui vont à l'encontre des règles logiques minées.
    """
    # TODO: Écrirec cette partie
    return NotImplementedError
