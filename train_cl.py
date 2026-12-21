#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cervical length (CL) regression on the real data.

    images of one exam -> UltraDINO -> PregnancyTransformer -> RegressionHead -> one CL (mm) per exam

One exam = one mother on one study_date. CL_manual is one value per exam, and we
do not know which image it was measured on. So the model gets all images of the exam.

Jacob's files are not changed. This script uses his PreTermDataset, CollateFn and
PregnancyBatchSampler (dataloader/dataloader.py) with ID='exam_id', so the images are
grouped by exam and not by child. The model is built by build_model in train_cl_dummy.py.

Run on NGC from the repo folder:
    python train_cl.py data.max_exams=100 training.epochs=1    # quick test
    python train_cl.py                                         # full run
    python train_cl.py "data.img_data=[]" info.name=cl_no_pixel_size

Split by mother: train.parquet -> training and validation, test.parquet -> test.
The model from the epoch with the lowest validation MAE is tested.
Results are saved in runs/<info.name>/. Only summary numbers are printed.
The files with the predictions have IDs, so they must stay on NGC.
"""
import copy
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dataloader.dataloader import CollateFn, PregnancyBatchSampler, PreTermDataset
from train_cl_dummy import build_model, mae, predict, set_seed
from utils.loss_utils import ModelLoss

warnings.filterwarnings("ignore", message="The image is already gray.")
torch.multiprocessing.set_sharing_strategy('file_system')  # as in Jacob's train.py
torch.set_float32_matmul_precision("high")

REPO = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO / 'confs' / 'training_confs' / 'cl_regression.yaml'
IMG = 'no_ocr_preprocessed_file_path'
PIXEL_SIZE = ['physical_delta_x', 'physical_delta_y']


def load_config():
    # Optional first argument: a .yaml file. The other arguments change single values, e.g. training.epochs=5
    args = sys.argv[1:]
    path = args.pop(0) if args and args[0].endswith('.yaml') else DEFAULT_CONFIG
    return OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(args))


def repo_path(path):
    """Paths in the config can be relative to the repo folder."""
    path = Path(str(path))
    return path if path.is_absolute() else (REPO / path).resolve()


def load_exams(path, cfg, var):
    """Reads one parquet file and keeps the image rows of the exams with a usable CL."""
    df = pl.read_parquet(repo_path(path))
    df = df.filter((pl.col(var) > cfg.data.cl_min) & (pl.col(var) <= cfg.data.cl_max))
    df = df.filter(pl.col(IMG).is_not_null() & pl.col('study_date').is_not_null())
    for key in cfg.data.img_data:
        if key in PIXEL_SIZE and isinstance(df.schema[key], pl.List):
            df = df.filter(pl.col(key).list.first().is_not_null())  # without a pixel size there is no mm
    df = df.unique(subset=[IMG], keep='first', maintain_order=True)  # twins: the same image is listed once per child
    return df.with_columns(pl.concat_str([pl.col('CPR_MOTHER').cast(pl.String), pl.lit('_'),
                                          pl.col('study_date').cast(pl.String)]).alias('exam_id'))


def split_by_mother(df, fraction, seed):
    """Moves a share of the mothers, with all their exams, to a second table."""
    mothers = sorted(df['CPR_MOTHER'].unique().to_list())
    np.random.default_rng(seed).shuffle(mothers)
    chosen = mothers[:max(1, round(fraction * len(mothers)))]
    is_chosen = pl.col('CPR_MOTHER').is_in(chosen)
    return df.filter(~is_chosen), df.filter(is_chosen)


def keep_some_exams(df, n, seed):
    """For a quick test: keeps n random exams."""
    exams = sorted(df['exam_id'].unique().to_list())
    if n <= 0 or n >= len(exams):
        return df
    np.random.default_rng(seed).shuffle(exams)
    return df.filter(pl.col('exam_id').is_in(exams[:n]))


def exam_labels(df, var):
    """One CL per exam, as a numpy array."""
    return df.group_by('exam_id').agg(pl.col(var).first())[var].to_numpy()


def make_loader(dataset, cfg, train):
    # Batches are filled with whole exams, up to batch_size images (Jacob's sampler)
    sampler = PregnancyBatchSampler(dataset.image_counts, cfg.data.batch_size, shuffle=train)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=cfg.data.workers,
                      pin_memory=train, collate_fn=CollateFn())


def summary(name, rows, train_mean):
    """Text with the results for one set of exams. Summary numbers only."""
    true = np.array([row['true_CL'] for row in rows], dtype=float)
    pred = np.array([row['pred_CL'] for row in rows], dtype=float)
    error = pred - true
    rng = np.random.default_rng(0)
    boot = [np.abs(error[rng.integers(0, len(error), len(error))]).mean() for _ in range(1000)]
    low, high = np.percentile(boot, [2.5, 97.5])
    lines = [f"{name} ({len(rows)} exams):",
             f"  Model MAE:    {np.abs(error).mean():5.2f} mm  (95% CI {low:.2f} to {high:.2f}, bootstrap over exams)",
             f"  Baseline MAE: {np.abs(train_mean - true).mean():5.2f} mm  (always predict the training mean, {train_mean:.1f} mm)",
             f"  Median error: {np.median(np.abs(error)):5.2f} mm   mean difference (model - manual): {error.mean():+.2f} mm",
             f"  Within 5 mm:  {100 * (np.abs(error) <= 5).mean():5.1f} %"]
    if pred.std() > 0 and true.std() > 0:
        lines[-1] += f"   correlation: {np.corrcoef(true, pred)[0, 1]:.2f}"
    short_true, short_pred = true < 25, pred < 25
    if 5 <= short_true.sum() <= len(true) - 5:
        sensitivity = (short_true & short_pred).sum() / short_true.sum()
        specificity = (~short_true & ~short_pred).sum() / (~short_true).sum()
        lines.append(f"  Short cervix (manual CL < 25 mm, {short_true.sum()} exams): "
                     f"sensitivity {100 * sensitivity:.0f} %, specificity {100 * specificity:.0f} %")
    return '\n'.join(lines)


def main():
    cfg = load_config()
    set_seed(cfg.seed)
    task = list(cfg.tasks.keys())[0]   # cervix
    var = cfg.tasks[task][0].variable  # CL_manual
    if 'weights_path' in cfg.model.vit:
        cfg.model.vit.weights_path = str(repo_path(cfg.model.vit.weights_path))

    # Data: the image rows of all exams with a CL. Everything is split by mother.
    train_df, val_df = split_by_mother(load_exams(cfg.data.train_path, cfg, var), cfg.data.val_fraction, cfg.seed)
    tables = {'train': train_df, 'val': val_df, 'test': load_exams(cfg.data.test_path, cfg, var)}
    if cfg.data.max_exams > 0:
        tables = {name: keep_some_exams(df, cfg.data.max_exams, cfg.seed) for name, df in tables.items()}

    mothers = {name: set(df['CPR_MOTHER'].unique().to_list()) for name, df in tables.items()}
    labels = {name: exam_labels(df, var) for name, df in tables.items()}
    for name, df in tables.items():
        print(f"{name:5s}: {len(labels[name]):6d} exams, {df.height:7d} images, {len(mothers[name]):6d} mothers")
    if min(len(values) for values in labels.values()) == 0:
        raise SystemExit("One of the three sets has no exam with a CL. Stopping.")
    shared = (mothers['train'] & mothers['val']) | (mothers['train'] & mothers['test']) | (mothers['val'] & mothers['test'])
    if len(shared) > 0:
        raise SystemExit(f"{len(shared)} mothers are in more than one set. Stopping.")

    # Pixel sizes are divided by their training mean, like in DataSplits.get_split
    norm = {}
    for key in cfg.data.img_data:
        column = tables['train'][key]
        norm[key] = column.list.first().mean() if isinstance(column.dtype, pl.List) else column.mean()

    # Mean and SD of the training labels (one value per exam). RegressionHead starts at zero,
    # so before training the model predicts the mean CL for everyone (= the baseline).
    train_mean, train_std = float(labels['train'].mean()), float(labels['train'].std())
    norm_dicts = {var: {'mean': train_mean, 'std': train_std}}

    # Jacob's dataset, with the images grouped by exam. In training, an exam gives at most batch_size images.
    sets = {name: PreTermDataset(df, cfg, train=(name == 'train'), max_images=cfg.data.batch_size,
                                 normalization_dict=norm, ID='exam_id') for name, df in tables.items()}
    loaders = {name: make_loader(dataset, cfg, train=(name == 'train')) for name, dataset in sets.items()}

    model = build_model(cfg, norm_dicts)
    if cfg.training.freeze_backbone:
        for p in model.vit_model.parameters():
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)  # lr goes down to 0
    loss_fn = ModelLoss(cfg)  # Jacob's loss: here L1 on the CL, so the loss is an error in mm

    out_dir = REPO / 'runs' / cfg.info.name
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / 'config.yaml')

    print(f"Backbone: {cfg.model.backbone} (frozen: {cfg.training.freeze_backbone}), "
          f"trainable parameters: {sum(p.numel() for p in trainable):,}, image data: {list(cfg.data.img_data)}, "
          f"device: {cfg.device.type}")
    print(f"Mean CL in the training set: {train_mean:.1f} mm (SD {train_std:.1f} mm)")
    start = time.time()
    print(f"Before training (predicts the mean): val MAE {mae(predict(model, loaders['val'], task, var)):.2f} mm"
          f"   ({time.time() - start:.0f} s)", flush=True)

    best = {'val_mae': float('inf'), 'epoch': 0, 'state': None}
    for epoch in range(1, cfg.training.epochs + 1):
        start = time.time()
        model.train()
        if cfg.training.freeze_backbone:
            model.vit_model.eval()  # a frozen backbone should not use dropout
        errors = []
        for data in loaders['train']:
            optimizer.zero_grad()
            outputs, _ = model(data)
            loss = loss_fn(outputs, data)
            loss.backward()
            optimizer.step()

            # Training error in mm, only exams with a CL
            mask = data['masks'][task][var].flatten()
            pred = outputs[task][var]['preds'].detach().flatten().cpu()
            true = data['labels'][task][var].flatten()
            errors.extend((pred - true).abs()[mask].tolist())
        loss_fn.reset()
        scheduler.step()

        val_mae = mae(predict(model, loaders['val'], task, var))
        if val_mae < best['val_mae']:
            best = {'val_mae': val_mae, 'epoch': epoch, 'state': copy.deepcopy(model.state_dict())}
        print(f"Epoch {epoch:3d}   train MAE {np.mean(errors):5.2f} mm   val MAE {val_mae:5.2f} mm"
              f"   ({time.time() - start:.0f} s)", flush=True)

    # Test the model from the epoch with the lowest val MAE
    if best['state'] is not None:
        model.load_state_dict(best['state'])
    results = [f"Run {cfg.info.name}: model from epoch {best['epoch']} (lowest val MAE)"]
    for name in ['val', 'test']:
        rows = predict(model, loaders[name], task, var)
        results.append(summary(f"{name} set", rows, train_mean))
        with open(out_dir / f'{name}_predictions.csv', 'w', newline='') as f:  # has IDs: keep it on NGC
            writer = csv.DictWriter(f, fieldnames=['ID', 'n_images', 'true_CL', 'pred_CL'])
            writer.writeheader()
            writer.writerows(rows)

    text = '\n'.join(results)
    print('\n' + text)
    (out_dir / 'results.txt').write_text(text + '\n')
    torch.save(model.state_dict(), out_dir / 'best_model.pt')
    print(f"Saved the model, the predictions, the results and the config in {out_dir}")


if __name__ == '__main__':
    main()
