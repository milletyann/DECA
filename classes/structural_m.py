from typing import Tuple
from torch import nn, Tensor

# avec PyTorch Geometric
# from torch_geometric.data import HeteroData
# from torch_geometric.nn import HeteroConv, SAGEConv, RGCNConv, Linear # preshot, on verra plus tard

from classes.config import DECAConfig

# ------------------------------------------------------------
# 2)a. Structural reasoning module
# ------------------------------------------------------------

class StructuralModule(nn.Module):
    """
    Un GNN (ou autre type de modèle TODO: à préciser) qui utilise le graphe de propriétés en entier (statique? Les timestamps quand même?).
    """
    def __init__(self, cfg: DECAConfig, metadata: Tuple):
        super().__init__()
        self.cfg = cfg
        self.metadata = metadata

        # TODO: Définir les couches du modèle (RGCN/HGT/HeteroConv à voir selon revue litt)

    def forward(self) -> Tensor:
        raise NotImplementedError
