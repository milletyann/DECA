from typing import Tuple
from torch import nn, Tensor

# avec PyTorch Geometric
# from torch_geometric.nn import HeteroConv, SAGEConv, RGCNConv, Linear # preshot, on verra plus tard

from classes.config import DECAConfig

# ------------------------------------------------------------
# 2)c. Recurrence (sequence) reasoning module
# ------------------------------------------------------------

class RecurrenceModule(nn.Module):
    """
    TODO: On fait quoi là? On cherche les schémas qui se répètent?... pour chaque séquence/candidature?
    """
    def __init__(self, cfg: DECAConfig, metadata: Tuple):
        super().__init__()
        self.cfg = cfg
        self.metadata = metadata

        # TODO: Choisir le type de modèle (GRU, Transformer, ...)

    def forward(self) -> Tensor:
        raise NotImplementedError
