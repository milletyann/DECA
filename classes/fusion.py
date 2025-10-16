import torch
from torch import nn, Tensor

# avec PyTorch Geometric
# from torch_geometric.nn import HeteroConv, SAGEConv, RGCNConv, Linear # preshot, on verra plus tard

from classes.config import DECAConfig

# ------------------------------------------------------------
# 3) Fusion layer
# ------------------------------------------------------------

class FusionHead(nn.Module):
    """
    Fusion of structural / temporal / sequence embeddings into one.
    """
    def __init__(self, cfg: DECAConfig):
        super().__init__()
        self.cfg = cfg

        # TODO : Supprimer ce placeholder et remplacer par la cross-attention (voir si on a le temps: je sais pas encore comment faire de la CA from scratch)

        # linear projections + weighted sum
        self.proj_struct = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.proj_time   = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.proj_seq    = nn.Linear(cfg.recurrence_hidden_dim, cfg.hidden_dim)

        self.fuser = nn.Sequential(
            nn.Linear(3 * cfg.hidden_dim, cfg.fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(cfg.fusion_dim, cfg.fusion_dim),
        )

        # Learn weights to balance contributions
        self.alpha = nn.Parameter(torch.tensor([0.34, 0.33, 0.33], dtype=torch.float))

    def forward(self) -> Tensor:
        """
        Returns: fused embeddings
        """
        return NotImplementedError