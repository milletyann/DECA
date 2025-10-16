from typing import Tuple
import torch
from torch import nn

# avec PyTorch Geometric

from classes.config import DECAConfig
from classes.dataloaders import JTHDataModule
from classes.model import DECAModel
from logical_rules.rules import rule_regularizer

# IDÉE: Utiliser Lightning PyTorch pour faciliter l'écriture (sais pas utiliser encore)
# ------------------------------------------------------------
# 7) Trainer
# ------------------------------------------------------------

class DECATrainer:
    def __init__(self, cfg: DECAConfig, model: DECAModel, data: JTHDataModule):
        self.cfg = cfg
        self.model = model.to(cfg.device)
        self.data = data
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        
        # exemples de loss (TODO: voir laquelle utiliser pour chaque tâche)
        self.ce  = nn.CrossEntropyLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()

    def train_one_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0

        # TODO: Est-ce qu'il faut faire une boucle de training pour chaque module? Ou on peut tout train en même temps?
        # Idée: Il faut faire une boucle par module puisque les loaders sont différents
        # TODO: Comment on fait la fusion pendant l'entraînement? On fusionne batch par batch pour entraîner la prédiction head?
        
        # TODO: faire pareil pour les 2 autres modules
        # Structural
        # for batch in self.data.struct_loader:
        #     batch = batch.to(self.cfg.device)

        #     # Structural forward
        #     h_struct = self.model.forward_structural(batch)
            
        #     # TODO: build targets

        #     logits = ...
        #     loss_pred = ...

        #     # 5) Rule regularizer (with rule penalization) TODO: changer le placeholder pour la pénalisation (trop basique?)
        #     loss_rule = rule_regularizer(logits, batch)
        #     loss = loss_pred + self.cfg.lambda_rule * loss_rule

        #     self.opt.zero_grad()
        #     loss.backward()
        #     self.opt.step()

        #     total_loss += float(loss.item())

        print(f"[epoch {epoch}] train loss: {total_loss:.4f}")

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        # TODO: mirror train with val/test splits + metrics (AUC for link, Acc for class, MAE/RMSE for time)
        pass