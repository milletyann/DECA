from torch import nn, Tensor

# avec PyTorch Geometric
# from torch_geometric.nn import HeteroConv, SAGEConv, RGCNConv, Linear # preshot, on verra plus tard

from classes.config import DECAConfig

# ------------------------------------------------------------
# 4) Prediction head
# ------------------------------------------------------------

class PredictionHead(nn.Module):
    """
    Based on fused embeddings, does the specific task.
    Tasks: TODO : Préciser quel genre de tâche on veut accomplir pour pouvoir mieux spécifier le modèle
      - candidate_job_link: link prediction score between one job and one candidate (need to create new links between jobs and candidates without intermediary event nodes)
      - next_event_class: multi-class logits over all event types (can also be binary: relatively to one event, is the next event more 'KO' or more 'next process step')
      - time_to_next_event: regression value (relatively to one event, when will this event occur? TODO : trouver un moyen de prédire 'never', idée: on prédit next_event_class d'abord puis on fait time_to_next_event sur toutes les candidatures qui ne sont pas KO en next event)
    """
    def __init__(self, cfg: DECAConfig, num_event_classes: int = 8):
        super().__init__()
        self.cfg = cfg

        # basique MLP pour interpréter les embeddings: 2 couches, dimension divisée par 2 et ReLU au milieu
        # TODO: personnaliser tout ça avec qqch de moins basique

        self.link_mlp = nn.Sequential(
            nn.Linear(cfg.fusion_dim, cfg.fusion_dim // 2),
            nn.ReLU(),
            nn.Linear(cfg.fusion_dim // 2, 1)
        )

        self.event_cls = nn.Sequential(
            nn.Linear(cfg.fusion_dim, cfg.fusion_dim // 2),
            nn.ReLU(),
            nn.Linear(cfg.fusion_dim // 2, num_event_classes)
        )

        self.time_reg = nn.Sequential(
            nn.Linear(cfg.fusion_dim, cfg.fusion_dim // 2),
            nn.ReLU(),
            nn.Linear(cfg.fusion_dim // 2, 1)
        )

    def forward(self, fused: Tensor) -> Tensor:
        if self.cfg.task == "candidate_job_link":
            return self.link_mlp(fused).squeeze(-1)      # on renvoie des logits
        elif self.cfg.task == "next_event_class":
            return self.event_cls(fused)                 # on renvoie des classes
        elif self.cfg.task == "time_to_next_event":
            return self.time_reg(fused).squeeze(-1)      # on renvoie un scalaire (un timestamp)
        else:
            raise ValueError(f"Unknown task: {self.cfg.task}")
