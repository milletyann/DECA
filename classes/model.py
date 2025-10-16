from torch import nn, Tensor

# avec PyTorch Geometric
#from torch_geometric.data import HeteroData

from classes.config import DECAConfig
from classes.structural_m import StructuralModule
from classes.temporal_m import TemporalModule
from classes.recurrence_m import RecurrenceModule
from classes.fusion import FusionHead
from classes.prediction_head import PredictionHead

# ------------------------------------------------------------
# 5) Full model wrapper
# ------------------------------------------------------------

class DECAModel(nn.Module):
    """
    Brings every module in the full DECA model.
    """
    def __init__(self, cfg: DECAConfig):
        super().__init__()
        self.cfg = cfg
        self.metadata = (cfg.node_types, cfg.edge_types)


        self.struct = StructuralModule(cfg, metadata=self.metadata)
        self.temp   = TemporalModule(cfg, metadata=self.metadata)
        self.recur  = RecurrenceModule(cfg, metadata=self.metadata)
        self.fusion = FusionHead(cfg)
        self.head   = PredictionHead(cfg)

    # TODO: Écrire cette partie + vérifier les types des objets retournés (pas forcément Tensor)
    # Accès aux méthodes forward des différents modules
    def forward_structural(self) -> Tensor:
        return NotImplementedError

    def forward_temporal(self) -> Tensor:
        return NotImplementedError

    def forward_recurrence(self) -> Tensor:
        return NotImplementedError

    def forward_predict(self) -> Tensor:
        return NotImplementedError
