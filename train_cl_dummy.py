#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cervical length (CL) regression on dummy data.

A first test of the pipeline before we have the real data:
    images -> backbone -> PregnancyTransformer -> RegressionHead -> one CL (mm) per pregnancy

The backbone is a tiny CNN (models/DummyBackbone.py). On NGC it can be swapped
for the real UltraDINO ViT with model.backbone=ultradino.

Run from any folder:
    python train_cl_dummy.py
    python train_cl_dummy.py training.epochs=5 data.draw_line=false
    python train_cl_dummy.py path/to/other_config.yaml training.epochs=5

The best model, the test predictions and the config are saved in runs/<info.name>/.
"""
import copy
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from dataloader.dummy_dataset import DummyCLDataset, collate_fn
from models.BirthModel import BirthModel
from models.DummyBackbone import DummyBackbone
from models.Predictor import RegressionHead
from models.PregnancyAttention import PregnancyTransformer
from models.Transform import Transform
from utils.loss_utils import ModelLoss

REPO = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO / 'confs' / 'training_confs' / 'cl_regression_dummy.yaml'


def load_config():
    # Optional first argument: a .yaml file. The other arguments change single values, e.g. training.epochs=5
    args = sys.argv[1:]
    path = args.pop(0) if args and args[0].endswith('.yaml') else DEFAULT_CONFIG
    return OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(args))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(cfg, norm_dicts):
    """Builds BirthModel like model_from_conf in utils/model_utils.py, but the backbone
    can be the dummy CNN, and there are only regression heads."""
    if cfg.model.backbone == 'dummy':
        backbone = DummyBackbone(in_channels=1, embed_dim=cfg.model.dummy_embed_dim)
    elif cfg.model.backbone == 'ultradino':
        # Needs the ultradino_finetune package (on NGC), so it is only imported here
        from utils.model_utils import vit_from_conf
        backbone = vit_from_conf(cfg)
    else:
        raise ValueError(f"Unknown backbone: {cfg.model.backbone}")
    dim = backbone.embed_dim

    # Image metadata (e.g. pixel spacing) goes in as extra tokens, like in model_from_conf
    if len(cfg.data.img_data) > 0:
        img_data_transform = Transform(len(cfg.data.img_data), dim)
    else:
        img_data_transform = nn.Identity()

    # Combines the images of one pregnancy into one feature vector (CLS token)
    sa = cfg.model.self_attention
    pregnancy_transformer = PregnancyTransformer(dim, sa.num_heads, sa.num_layers, sa.dropout,
                                                 sa.embed_dropout, sa.image_dropout, sa.feature_noise)

    # The regression head on top: one per variable in cfg.tasks (here cervix/CL)
    heads = nn.ModuleDict()
    for task, task_cfgs in cfg.tasks.items():
        heads[task] = nn.ModuleDict()
        for task_cfg in task_cfgs:
            heads[task][task_cfg.variable] = RegressionHead(dim, cfg.model.head.dropout,
                                                            list(cfg.model.head.layer_dims),
                                                            norm_dict=norm_dicts.get(task_cfg.variable))

    model_parts = nn.ModuleDict({'vit_model': backbone,
                                 'ehr_model': nn.Identity(),               # no EHR data here
                                 'ehr_transform': nn.Identity(),
                                 'segmentation_transform': nn.Identity(),  # no segmentations here
                                 'img_data_transform': img_data_transform,
                                 'pregnancy_transformer': pregnancy_transformer,
                                 'heads': heads})

    model = BirthModel(model_parts, aux_method=cfg.auxiliary.method, device=cfg.device.type)
    return model.to(cfg.device.type)


def predict(model, loader, task, var):
    """Returns the true and the predicted CL for every pregnancy that has a label."""
    model.eval()
    rows = []
    with torch.no_grad():
        for data in loader:
            outputs, _ = model(data)
            preds = outputs[task][var]['preds'].flatten().cpu().tolist()
            labels = data['labels'][task][var].flatten().tolist()
            masks = data['masks'][task][var].flatten().tolist()
            n_images = torch.bincount(data['pregnancy_indices'], minlength=len(data['IDs'])).tolist()

            for ID, n, true_cl, pred_cl, has_label in zip(data['IDs'], n_images, labels, preds, masks):
                if has_label:
                    rows.append({'ID': ID, 'n_images': n, 'true_CL': true_cl, 'pred_CL': pred_cl})
    return rows


def mae(rows, key='pred_CL'):
    # Mean absolute error in mm
    return float(np.mean([abs(row[key] - row['true_CL']) for row in rows]))


def main():
    cfg = load_config()
    set_seed(cfg.seed)
    task = list(cfg.tasks.keys())[0]   # cervix
    var = cfg.tasks[task][0].variable  # CL

    # Dummy data: separate random sets for training, validation and test
    train_set = DummyCLDataset(cfg, cfg.data.n_train, seed=cfg.seed + 1)
    val_set = DummyCLDataset(cfg, cfg.data.n_val, seed=cfg.seed + 2)
    test_set = DummyCLDataset(cfg, cfg.data.n_test, seed=cfg.seed + 3)

    train_loader = DataLoader(train_set, batch_size=cfg.data.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=cfg.data.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=cfg.data.batch_size, shuffle=False, collate_fn=collate_fn)

    # Mean and SD of the training labels. RegressionHead starts at zero, so before
    # training the model predicts the mean CL for everyone (= the baseline).
    norm_dicts = train_set.get_mean_std()
    train_mean = norm_dicts[var]['mean']

    model = build_model(cfg, norm_dicts)
    if cfg.training.freeze_backbone:
        for p in model.vit_model.parameters():
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)  # lr goes down to 0
    loss_fn = ModelLoss(cfg)  # Jacob's loss: here L1 on the CL; pregnancies without a CL are skipped

    print(f"Pregnancies: train {len(train_set)}, val {len(val_set)}, test {len(test_set)}")
    print(f"Backbone: {cfg.model.backbone}, trainable parameters: {sum(p.numel() for p in trainable):,}, "
          f"device: {cfg.device.type}")
    print(f"Mean CL in the training set: {train_mean:.1f} mm")
    print(f"Before training (predicts the mean): val MAE {mae(predict(model, val_loader, task, var)):.2f} mm")

    best = {'val_mae': float('inf'), 'epoch': 0, 'state': None}
    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        errors = []
        for data in train_loader:
            optimizer.zero_grad()
            outputs, _ = model(data)
            loss = loss_fn(outputs, data)
            loss.backward()
            optimizer.step()

            # Training error in mm (with dropout on), only pregnancies with a CL
            mask = data['masks'][task][var].flatten()
            pred = outputs[task][var]['preds'].detach().flatten().cpu()
            true = data['labels'][task][var].flatten()
            errors.extend((pred - true).abs()[mask].tolist())
        loss_fn.reset()
        scheduler.step()

        val_mae = mae(predict(model, val_loader, task, var))
        if val_mae < best['val_mae']:
            best = {'val_mae': val_mae, 'epoch': epoch, 'state': copy.deepcopy(model.state_dict())}
        print(f"Epoch {epoch:3d}   train MAE {np.mean(errors):5.2f} mm   val MAE {val_mae:5.2f} mm")

    # Test the model from the epoch with the lowest val MAE
    model.load_state_dict(best['state'])
    test_rows = predict(model, test_loader, task, var)
    for row in test_rows:
        row['baseline_CL'] = train_mean

    print(f"\nTest set ({len(test_rows)} pregnancies with a CL), model from epoch {best['epoch']}:")
    print(f"  Model MAE:    {mae(test_rows):5.2f} mm")
    print(f"  Baseline MAE: {mae(test_rows, key='baseline_CL'):5.2f} mm  (always predict the training mean)")

    # Save the results
    out_dir = REPO / 'runs' / cfg.info.name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best['state'], out_dir / 'best_model.pt')
    OmegaConf.save(cfg, out_dir / 'config.yaml')
    with open(out_dir / 'test_predictions.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['ID', 'n_images', 'true_CL', 'pred_CL', 'baseline_CL'])
        writer.writeheader()
        for row in test_rows:
            writer.writerow({key: round(value, 2) if isinstance(value, float) else value
                             for key, value in row.items()})
    print(f"Saved the model, the test predictions and the config in {out_dir}")


if __name__ == '__main__':
    main()
