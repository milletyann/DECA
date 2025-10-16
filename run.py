# import d'autres fichiers
from classes.config import DECAConfig
from classes.dataloaders import JTHDataModule
from classes.model import DECAModel
from classes.trainer import DECATrainer
from logical_rules.rules import rule_feature_augmentation

# ------------------------------------------------------------
# 8) All-in-one run
# ------------------------------------------------------------

def main():
    cfg = DECAConfig(
        candidates_csv="datasets/JTH/candidates.csv",
        jobs_csv="datasets/JTH/jobs.csv",
        applications_csv="datasets/JTH/applications.csv",
        task='candidate_job_link'
    )
    
    # Data
    dm = JTHDataModule(cfg)
    
    graph = dm.build_graph()
    #rule_feature_augmentation(graph) # si on veut ajouter les règles aux features
    dm.build_task_datasets()
    dm.build_loaders()

    # Model
    model = DECAModel(cfg)

    print()
    print(cfg)
    print()
    print(model)
    print()
    print(dm)
    print()

    # Train
    trainer = DECATrainer(cfg, model, dm)
    for epoch in range(cfg.epochs):
        trainer.train_one_epoch(epoch)
        trainer.evaluate()
    
    # # TODO: écrire la partie pour sauvegarder les poids entraînés
    
    # # Test
    # # TODO: écrire la partie test

if __name__ == "__main__":
    main()