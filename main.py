# main.py

from config import *
from utils.seed import set_seed
from data.splits import create_lesion_kfold_splits
from data.transforms import get_transforms
from data.datamodule import ImageDataModule
from models.efficientnet import EfficientNetLit

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import WeightedRandomSampler

import torch
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

from utils.make_sampler import make_sampler
from pytorch_lightning.callbacks import BackboneFinetuning
import wandb


def lr_lambda(epoch):
    return 1.5


def main():
    set_seed(SEED)

    all_fold_metrics = []


    for fold in range(1, N_FOLDS + 1):
        current_synth_dir = SYNTH_BASE_DIR / f"fold_{fold}"
        current_synth_csv = current_synth_dir / "metadata_synth.csv"

        if not (current_synth_dir.exists() and current_synth_csv.exists()):
            current_synth_dir = None
            current_synth_csv = None

        train_df, val_df, test_df, classes = create_lesion_kfold_splits(
            metadata_csv=METADATA_DIR,
            images_dir=DATA_DIR,
            seed=SEED,
            n_folds=5,
            fold=fold,
            test_size=TEST_SIZE,
            val_size=VAL_SIZE,
            synth_metadata_csv=current_synth_csv, 
            synth_images_dir=current_synth_dir,
            synth_fraction=SYNTH_FRACTION, 
        )
        # -------------------------------------------------------------
        
        print(
            len(train_df),
            len(val_df),
            len(test_df),
            train_df.lesion_id.nunique(),
            val_df.lesion_id.nunique(),
            test_df.lesion_id.nunique(),
        )
    
        print("TRAIN class distribution:")
        print(train_df["label"].value_counts().sort_index())
        
        train_sampler = make_sampler(train_df["label"].values)
    
        train_tfms, val_tfms, synth_tfms = get_transforms(size=IMG_SIZE)
    
        datamodule = ImageDataModule(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            train_tfms=train_tfms,
            val_tfms=val_tfms,
            synth_tfms=synth_tfms,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            train_sampler=train_sampler,
         )
    
        
        model = EfficientNetLit(
            num_classes=len(classes),
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            dropout=DROPOUT,
        )
    
    
        wandb_logger = WandbLogger(
            project="skin-lesion-classification",   
            name=f"nv_balanced_{fold}",    
            group="78_new",              
            config={
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "dropout": DROPOUT,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "unfreeze_epoch": UNFREEZE,
                "fold": fold,
            },
        )

    
        early_stop = pl.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            mode="min",
            verbose=True,
        )

        ckpt_callback = ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            dirpath=f"logs/efficientnet/nv_balanced_{fold}/checkpoints",
            filename="best",
        )

        backbone_finetuning = BackboneFinetuning(
            unfreeze_backbone_at_epoch=UNFREEZE,  
            lambda_func=lr_lambda,
            backbone_initial_ratio_lr=10,   
            should_align=True,
            train_bn=True,
            verbose=True,
        )
    
    
        trainer = pl.Trainer(
            max_epochs=EPOCHS,
            accelerator="gpu",
            devices=1,
            logger=wandb_logger,
            callbacks=[
                ckpt_callback,
                early_stop,
                backbone_finetuning,
            ],
            log_every_n_steps=10,
        )
    
        trainer.fit(model, datamodule=datamodule)

        test_metrics = trainer.test(
            model,
            datamodule=datamodule,
            ckpt_path=ckpt_callback.best_model_path,
        )
        
        all_fold_metrics.append(test_metrics[0])

        wandb_logger.log_metrics({
            "best_val_balanced_acc": ckpt_callback.best_model_score.item(),
            "test_balanced_acc": test_metrics[0]["test_balanced_acc"],
        })

        wandb.finish()


    print("\n CROSS-VALIDATION RESULTS")
    for i, m in enumerate(all_fold_metrics, 1):
        print(f"Fold {i}: {m}")

    mean_bal_acc = np.mean(
        [m["test_balanced_acc"] for m in all_fold_metrics]
    )
    print(f"\n MEAN BALANCED ACC: {mean_bal_acc:.4f}")


if __name__ == "__main__":
    main()
