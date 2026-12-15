#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dummy data for testing cervical length (CL) regression before we have the real data.

DummyCLDataset gives one pregnancy per item, in the same format as PreTermDataset
in dataloader.py. collate_fn makes a batch with the same keys and shapes as
CollateFn in dataloader.py (without the padding), but it only needs torch and numpy.
So the model and the loss code are the same as for the real data.

How the dummy data is made:
  - Each pregnancy gets a CL in mm: random normal(cl_mean, cl_sd), cut to [cl_min, cl_max].
  - Each pregnancy has between min_images and max_images images.
  - Each image is random noise plus a bright horizontal line. The line length follows
    the CL, with a small random error per image (like a new measurement).
    So a model can learn the CL from the images.
  - With draw_line = False the images are only noise. Then the model should not beat
    "always predict the mean CL". This checks that nothing leaks.
  - Some pregnancies (missing_fraction) have no CL. Like in the real data, the label
    is then 0 and the mask is False, so the loss and the results skip them.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


class DummyCLDataset(Dataset):
    def __init__(self, cfg, n_pregnancies, seed):
        super().__init__()
        self.tasks = cfg.tasks
        self.img_size = cfg.data.img_size
        self.draw_line = cfg.data.draw_line
        self.seed = seed

        rng = np.random.default_rng(seed)

        # One CL (mm), one number of images and one "has a label" flag per pregnancy
        self.cl_mm = np.clip(rng.normal(cfg.data.cl_mean, cfg.data.cl_sd, n_pregnancies),
                             cfg.data.cl_min, cfg.data.cl_max)
        self.n_images = rng.integers(cfg.data.min_images, cfg.data.max_images + 1, n_pregnancies)
        self.has_label = rng.random(n_pregnancies) >= cfg.data.missing_fraction

    def __len__(self):
        return len(self.cl_mm)

    def get_mean_std(self):
        # Mean and SD of the CL labels (only pregnancies with a label), per variable.
        # RegressionHead uses them, so before training it predicts the mean CL.
        values = self.cl_mm[self.has_label]
        norm_dict = {'mean': float(values.mean()), 'std': float(values.std())}
        return {task_cfg.variable: norm_dict for task_cfgs in self.tasks.values() for task_cfg in task_cfgs}

    def make_image(self, cl_mm, rng):
        h, w = self.img_size
        img = rng.normal(0.0, 1.0, size=(h, w))          # background: random noise

        if self.draw_line:
            px_per_mm = w / 70                             # the image is 70 mm wide
            measured_mm = cl_mm + rng.normal(0.0, 1.0)     # small error per image
            length = int(np.clip(round(measured_mm * px_per_mm), 1, w))
            row = rng.integers(0, h - 1)
            start = rng.integers(0, w - length + 1)
            img[row:row + 2, start:start + length] += 3.0  # bright line, 2 pixels thick

        return torch.tensor(img, dtype=torch.float32)[None, None]  # shape (1, 1, h, w)

    def __getitem__(self, idx):
        # The same random numbers every time for this pregnancy, so the data stays the same between epochs
        rng = np.random.default_rng([self.seed, idx])
        cl_mm = float(self.cl_mm[idx])
        has_label = bool(self.has_label[idx])

        images = [{'imgs': self.make_image(cl_mm, rng),
                   'img_path': None,
                   'img_data': torch.tensor([]),                       # no image metadata
                   'segmentation': torch.tensor([], dtype=torch.bool)}  # no segmentation
                  for _ in range(self.n_images[idx])]

        # The CL goes under every task/variable in the config (here cervix/CL).
        # No label: CL = 0 and mask = False, like CL = 0 (missing) in the real data.
        labels, masks = {}, {}
        for task, task_cfgs in self.tasks.items():
            labels[task], masks[task] = {}, {}
            for task_cfg in task_cfgs:
                labels[task][task_cfg.variable] = torch.tensor([cl_mm if has_label else 0.0], dtype=torch.float32)
                masks[task][task_cfg.variable] = torch.tensor([has_label])

        return {'ehr_data': torch.tensor([]),  # no EHR data
                'labels': labels,
                'masks': masks,
                'ID': f'dummy_{self.seed}_{idx}',
                'treatment': False,
                'images': images}


def collate_fn(batch):
    """Makes one batch from a list of pregnancies.
    Same keys and shapes as CollateFn in dataloader.py (with target_size=None)."""
    imgs, img_paths, img_data, segmentations, pregnancy_indices = [], [], [], [], []
    for pregnancy_idx, sample in enumerate(batch):
        for img in sample['images']:
            imgs.append(img['imgs'])
            img_paths.append(img['img_path'])
            img_data.append(img['img_data'])
            segmentations.append(img['segmentation'])
            pregnancy_indices.append(pregnancy_idx)

    def stack(key):
        # labels or masks: {task: {variable: tensor of shape (n_pregnancies, 1)}}
        return {task: {var: torch.stack([sample[key][task][var] for sample in batch])
                       for var in batch[0][key][task]}
                for task in batch[0][key]}

    return {'imgs': torch.cat(imgs, dim=0),
            'img_paths': img_paths,
            'img_data': torch.stack(img_data),
            'ehr_data': torch.stack([sample['ehr_data'] for sample in batch]),
            'masks': stack('masks'),
            'IDs': [sample['ID'] for sample in batch],
            'treatment': [sample['treatment'] for sample in batch],
            'labels': stack('labels'),
            'segmentations': torch.stack(segmentations),
            'pregnancy_indices': torch.tensor(pregnancy_indices, dtype=torch.long)}
