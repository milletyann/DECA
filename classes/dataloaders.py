from typing import Optional
from torch.utils.data import Dataset, DataLoader

# avec PyTorch Geometric
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

from classes.config import DECAConfig

# ------------------------------------------------------------
# 1) Data module – loading, graph construction, batching
# ------------------------------------------------------------

class JTHDataModule:
    """
    This does:
      - Reading CSVs
      - Building HeteroData (with node/edge indices, features, timestamps)
      - Creating train/val/test splits
      - Creating loaders for:
          * Structural learning
          * Temporal learning
          * Recurrence/Sequence learning
      - À VOIR: construire des features dérivées des règles logiques (comme inputs plutôt que comme pénalisateur dans la loss)?
    """
    def __init__(self, cfg: DECAConfig):
        self.cfg = cfg
        self.graph: Optional[HeteroData] = None

        # These are task-specific datasets you’ll create from the raw graph
        self.struct_loader: Optional[NeighborLoader] = None
        self.temporal_dataset: Optional[Dataset] = None
        self.temporal_loader: Optional[DataLoader] = None
        self.sequence_dataset: Optional[Dataset] = None # TODO: voir avec Julien/Stefania parce que c'est eux qui voulaient apprendre de la récurrence de certains patterns (récurrence des candidatures, des )
        self.sequence_loader: Optional[DataLoader] = None
        
        # TODO: Finir cette partie


    def build_graph(self) -> HeteroData:
        """
        Read CSVs, build heterogeneous graph.
        """
        data = HeteroData()

        # Structural loader (random subgraphs: TODO pas de meilleure idée pour l'instant)
        structural_loader = NeighborLoader(data, num_neighbors=[15, 10], batch_size=32)

        # Temporal loader (séquences d'évents ordonnés par date: TODO peaufiner ça)
        temporal_dataset = TemporalDataset(data)
        temporal_loader = DataLoader(temporal_dataset, batch_size=16, shuffle=False)

        # Recurrence loader (extract event schemas: TODO miner des patterns fréquents? TODO mieux comprendre ça)
        recurrence_dataset = RecurrenceDataset(data)
        recurrence_loader = DataLoader(recurrence_dataset, batch_size=16, shuffle=True)


        # TODO: Créer le graphe
        
        self.graph = data
        return data

    def build_task_datasets(self):
        """
        Extract the right view of the graph for the different modules (structural, temporal & recurrence/sequence).
        Same graph, different info highlighted.
        """
        # TODO: Extraire du graphe les vues adaptées aux 3 modules. Les stocker dans self.*datasets
        pass

    def build_loaders(self):
        """
        Build loaders from the datasets to get structural, temporal & recurrence/sequence batches.
        """
        # TODO: Stocker les loaders
        
        # TEST: Structural neighbor sampler over the hetero graph
        # self.struct_loader = NeighborLoader(
        #     self.graph,
        #     num_neighbors=list(self.cfg.num_neighbors),
        #     batch_size=self.cfg.batch_size,
        #     shuffle=True
        # )
        
        # TODO: Finir cette partie et corriger si besoin (pas au point sur NeighborLoader)
        
        
# TEMPORAL DATASET
class TemporalDataset:
    def __init__(self, cfg: DECAConfig):
        self.cfg = cfg
        self.graph: Optional[HeteroData] = None
 
        # TODO: Finir cette partie
    
    def build_temporal_dataset(self):
        raise NotImplementedError

# RECURRENCE DATASET
class RecurrenceDataset:
    def __init__(self, cfg: DECAConfig):
        self.cfg = cfg
        self.graph: Optional[HeteroData] = None
 
        # TODO: Finir cette partie
    
    def build_temporal_dataset(self):
        raise NotImplementedError

