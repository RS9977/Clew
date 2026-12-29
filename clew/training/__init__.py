"""Training code for the Clew cost model (five-member ensemble, seeds/members 0-4;
member m is the paper's cost model f_{m+1}).

Recipe that produced the released cost models seed{m}:

  stage 1  (train_variant.py) weighted loss, bootstrap resample m, 100 epochs, AdamW lr 3e-4, 5% warm-up +
           cosine per step, torch/np seed 0+m, grad clip 1.0, Huber delta 1.0, best epoch by weighted val loss
           on the 193 val programs
  stage 2  (train_stage2.py) 30 epochs, AdamW lr 5e-5, CosineAnnealingLR per epoch, torch/np seed 2000+m, same
           bootstrap resample and weighted loss, selection = mean val `code` Huber over the 193 val programs,
           epoch 0 (= stage-1 weights) selectable

Run both stages with  python scripts/train.py --member 0 --out runs/m0  (see docs/training.md for the data it needs).
"""
