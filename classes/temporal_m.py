from typing import Tuple
from torch import nn, Tensor

# avec PyTorch Geometric
# from torch_geometric.nn import HeteroConv, SAGEConv, RGCNConv, Linear # preshot, on verra plus tard

from classes.config import DECAConfig

# ------------------------------------------------------------
# 2)b. Temporal reasoning module
# ------------------------------------------------------------

class TemporalModule(nn.Module):
    """
    Encoder/GNN Temporel qui comprend les interactions type (u, v, time) pour produire des embeddings "time-aware".
    """
    def __init__(self, cfg: DECAConfig, metadata: Tuple):
        super().__init__()
        self.cfg = cfg
        self.metadata = metadata

        # TODO: Choisir le modèle (TGAT/TGN ou time-encoding + MLP) et l'initialiser

    def forward(self) -> Tensor:
        raise NotImplementedError
