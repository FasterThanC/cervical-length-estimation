#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 11:33:56 2026

@author: jacob
"""

from torch.utils.data import Dataset
import torch
import numpy as np
from PIL import Image
import albumentations as A
import polars as pl
from torch.utils.data import DataLoader, Sampler
import random


FUS13M_MEAN = 0.1842924807
FUS13M_STD = 0.2187705424
        
class PreTermDataset(Dataset):
    def __init__(self, df, cfg, train, max_images, normalization_dict, ID='CPR_CHILD'):

        super().__init__()
        self.img_size = cfg.data.img_size
        self.ehr_vars = cfg.data.ehr_data
        self.img_data_vars = cfg.data.img_data
        self.norm_mean = 0.1842924807
        self.norm_std = 0.2187705424       
        self.train = train
        self.setup_transforms()
        self.ID_var = ID
        self.normalization_dict = normalization_dict
        self.get_segs = 'segmentation' in cfg.tasks.keys() or cfg.data.segmentation
        self.remove = cfg.data.remove
        self.max_images = max_images
        self.tasks = cfg.tasks

        condition = (pl.col('pprom') |
                     (~pl.col('induced') & ~pl.col('c-section')) |
                     (pl.col('c-section') & (pl.col('c-section_during_birth') |
                                             pl.col('contractions_with_preterm_birth')) &
                      ~pl.col('induced')))
        
        for var in cfg.data.remove:  
            df = df.filter(~pl.col(var))
        
        self.df = df.with_columns(pl.when(condition).then(100).otherwise(pl.col('GA')//7).alias('GA_valid'),
                                  (pl.col('GA') // 7).alias('GA_weeks'))
        
                            
        self.groups = (self.df.with_row_index("img_idx").group_by(ID, maintain_order=True).agg(pl.col("img_idx")))
        self.pregnancy_ids = self.groups[ID].to_list()
        self.pregnancy_indices = self.groups["img_idx"].to_list()
        self.image_counts = [len(indices) for indices in self.pregnancy_indices]
        
    def get_mean_std(self):
        norm_dicts = {}
    
        for task, task_cfgs in self.tasks.items():
            for task_cfg in task_cfgs:
                if task_cfg.get('metric_type') != 'regression':
                    continue
    
                var_name = task_cfg.get('variable')
    
                if isinstance(var_name, str):
                    columns = [var_name]
                    key = var_name
                else:
                    columns = var_name
                    key = '_'.join(var_name)                    

                values = self.df.select(pl.mean_horizontal([pl.col(v) for v in columns]).alias(key))[key]
                norm_dicts[key] = {'mean': values.mean(),
                                   'std': values.std()}

        return norm_dicts


    def setup_transforms(self):
        if self.train:
            self.transforms = A.Compose([A.Resize(height=self.img_size[0], width=self.img_size[1]),
                                         A.RandomBrightnessContrast(brightness_limit=(-0.3, 0.3), contrast_limit=(-0.3, 0.3), p=0.15),
                                         A.RandomGamma(gamma_limit=(80, 120), p=0.15),
                                         A.GaussNoise(std_range=(0.05, 0.2), p=0.15),
                                         #A.GridDistortion(num_steps=5, distort_limit=(-0.3, 0.3), p=0.5),
                                         A.HorizontalFlip(p=0.5),
                                         #A.VerticalFlip(p=0.5),
                                         A.ToGray(p=1.0, num_output_channels=1),
                                         A.Normalize(mean=self.norm_mean, std=self.norm_std),
                                         A.ToTensorV2()])
        
        else:
            self.transforms = A.Compose([A.Resize(height=self.img_size[0], width=self.img_size[1]),
                                         A.ToGray(p=1.0, num_output_channels=1),
                                         A.Normalize(mean=self.norm_mean, std=self.norm_std),
                                         A.ToTensorV2()])        
        
    def __getitem__(self, idx):
        return self.getitem(idx)
        
    
    def __len__(self):
        return len(self.pregnancy_ids)

    def get_pregnancy_data(self, data):
        #Get treatment status
        treatment = bool(data.get('progesterone') or data.get('cerclage'))
        
        #Prepare EHR data
        ehr_data = []
        for key in self.ehr_vars:
            if isinstance(key, str):                
                if key.lower() == 'treatment':
                    ehr_data.append(treatment)
                else:
                    ehr_data.append(float(data.get(key) or 0.0) / self.normalization_dict[key])
            else:
                var_name = '_'.join(key)
                values = [float(data[k]) for k in key if data.get(k) is not None]
                value = sum(values) / len(values) if values else 0.0
                ehr_data.append(value / self.normalization_dict[var_name])

        ehr_data = torch.tensor(ehr_data)
                
        #Prepare labels & masks
        labels = {}
        masks = {}
               
        for task, task_cfgs in self.tasks.items():
            labels[task] = {}
            masks[task] = {}
            for task_cfg in task_cfgs:
                #Get variable value
                var_name = task_cfg.get('variable')
                mask_value = task_cfg.get('mask_value')

                if isinstance(var_name, str):
                    var = data.get(var_name)
                    var = float(var) if var is not None else 0.0
                else:
                    values = [float(data[v]) for v in var_name if data.get(v) is not None]
                    var = sum(values) / len(values) if values else 0.0
                    var_name = '_'.join(var_name)
                        
                #Check for a condition on the task
                conditions = task_cfg.get('conditional') or []
                cond = 1
                for condition in conditions:
                    if data.get(condition[0]) != condition[1]:
                        cond = 0
                        
                if mask_value is not None and var == mask_value:
                    cond = 0
                    
                clip = task_cfg.get('clip')
                if clip:
                    var = max(clip[0], min(var, clip[1]))
                var = torch.tensor([var], dtype=torch.float32)
                
                #Check if task has cutoffs and apply them
                cutoffs = task_cfg.get('cutoffs')
                metric_type = task_cfg.get('metric_type')
                if cutoffs:
                    if metric_type == 'regression':
                        labels[task][var_name] = var
                        if not cond:
                            masks[task][var_name] = torch.tensor([0])
                        else:
                            masks[task][var_name] = torch.tensor([data.get('GA_valid')])
                    else:
                        for cutoff in cutoffs:
                            name = f"{var_name}_{cutoff}"
                            labels[task][name] = var
                            if not cond or (data.get('GA_valid') < cutoff):
                                masks[task][name] = torch.tensor([False])
                            else:
                                masks[task][name] = torch.tensor([True])
                else:
                    labels[task][var_name] = var
                    masks[task][var_name] = torch.tensor([bool(cond)])
                        
        #Get patient identifier
        ID = data.get(self.ID_var)
                    
        return {'ehr_data': ehr_data,
                'labels': labels,
                'masks': masks,
                'ID': ID,
                'treatment': treatment}


    def get_image_data(self, data):
        #Get segmentations
        if self.get_segs:
            segmentation = np.load(data.get('segmentation_path'))['seg_logits']
            segmentation = np.isin(segmentation, self.seg_labels)
            segmentation = torch.from_numpy(segmentation)
        else:
            segmentation = torch.tensor([], dtype=torch.bool)
 
        #Prepare Image
        img_path = data.get('no_ocr_preprocessed_file_path')
        img = Image.open(img_path)
        # img = np.zeros((224,224))
        img = np.asarray(img)

        h,w  = img.shape[:2]

        img = self.transforms(image=img)['image']
        imgs = img.unsqueeze(0)
        
        #Prepare image metadata
        img_data = []
        for key in self.img_data_vars:
            data_temp = data.get(key) or 0.0
            #Correct physical deltas    
            if key == 'physical_delta_x' and data_temp != 0:
                data_temp = data_temp[0] / self.normalization_dict[key]
                data_temp = (w/self.img_size[1]) * data_temp
            elif key == 'physical_delta_y' and data_temp != 0:
                data_temp = data_temp[0] / self.normalization_dict[key]
                data_temp = (h/self.img_size[0]) * data_temp
            else:
                data_temp = data_temp / self.normalization_dict[key]
            
            img_data.append(data_temp)
        
        img_data = torch.tensor(img_data)
        


        return {'imgs': imgs, 
                'img_path': img_path,
                'img_data': img_data, 
                'segmentation': segmentation}

    def getitem(self, idx):
        indices = self.pregnancy_indices[idx]
        if (len(indices) > self.max_images) and self.train:
            indices = random.sample(indices, self.max_images)
        
        #Pregnancy information (same across images)
        data = self.df.row(indices[0], named=True)
        pregnancy_data = self.get_pregnancy_data(data)
        
        #Images
        image_data = [self.get_image_data(self.df.row(i, named=True)) for i in indices]
        
        return {**pregnancy_data,
                'images': image_data}

class CollateFn:
    def __init__(self, target_size=None):
        self.target_size = target_size
    
    def __call__(self, batch):
        imgs = []
        img_paths = []
        img_data = []
        segmentations = []
        pregnancy_indices = []
        
        for pregnancy_idx, sample in enumerate(batch):
            for img in sample['images']:
                imgs.append(img['imgs'])
                img_paths.append(img['img_path'])
                img_data.append(img['img_data'])
                segmentations.append(img['segmentation'])
                pregnancy_indices.append(pregnancy_idx)
        
        imgs = torch.cat(imgs, dim=0)
        img_data = torch.stack(img_data)
        segmentations = torch.stack(segmentations)
        pregnancy_indices = torch.tensor(pregnancy_indices, dtype=torch.long)
        
        # Pregnancy-level data
        ehr_data = torch.stack([sample['ehr_data'] for sample in batch])
        masks = {task: {key: torch.stack([sample['masks'][task][key] for sample in batch])
                        for key in batch[0]['masks'][task]} for task in batch[0]['masks']}
        IDs = [sample['ID'] for sample in batch]
        treatment = [sample['treatment'] for sample in batch]
        labels = {task: {key: torch.stack([sample['labels'][task][key] for sample in batch])
                         for key in batch[0]['labels'][task]} for task in batch[0]['labels']}
        
        if self.target_size is not None:
            #Pad batch to batch_size
            n_pad = self.target_size - imgs.shape[0]
    
            if n_pad > 0:
                # Dummy pregnancy index
                dummy_idx = len(batch)
            
                # Pad images and image-level data
                imgs = torch.cat([imgs, torch.zeros((n_pad, *imgs.shape[1:]), dtype=imgs.dtype)])
                assert imgs.shape[0] == self.target_size
            
                img_data = torch.cat([img_data, torch.zeros((n_pad, *img_data.shape[1:]), dtype=img_data.dtype)])
            
                segmentations = torch.cat([segmentations, torch.zeros((n_pad, *segmentations.shape[1:]), dtype=segmentations.dtype)])
            
                img_paths.extend([None] * n_pad)
            
                # Assign padded images to dummy pregnancy
                pregnancy_indices = torch.cat([pregnancy_indices, torch.full((n_pad,), dummy_idx, dtype=torch.long)])
            
                # Add dummy pregnancy-level entry
                ehr_data = torch.cat([ehr_data, torch.zeros((1, *ehr_data.shape[1:]), dtype=ehr_data.dtype)])
            
                for task in labels:
                    for key in labels[task]:
                        labels[task][key] = torch.cat([labels[task][key], torch.zeros((1, *labels[task][key].shape[1:]),
                                                                                      dtype=labels[task][key].dtype)])

                        masks[task][key] = torch.cat([masks[task][key], torch.zeros((1, *masks[task][key].shape[1:]),
                                                                                    dtype=masks[task][key].dtype)])
                        
                IDs.append(None)
                treatment.append(None)
                
        return {"imgs": imgs,
                "img_paths": img_paths,
                "img_data": img_data,
                "ehr_data": ehr_data,
                "masks": masks,
                "IDs": IDs,
                "treatment": treatment,
                "labels": labels,
                "segmentations": segmentations,
                "pregnancy_indices": pregnancy_indices}


class PregnancyBatchSampler(Sampler):
    def __init__(self, image_counts, batch_size, shuffle=True):
        self.image_counts = image_counts
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.sizes = [min(c, batch_size) for c in image_counts]

        # Deterministic first-fit-decreasing packing (used when shuffle=False)
        order = sorted(range(len(self.sizes)), key=lambda i: self.sizes[i], reverse=True)
        self.fixed_batches = self._pack(order, first_fit=True)

        # Estimated length for the shuffled case (varies by a batch or so per epoch)
        self._len = len(self._pack(random.sample(range(len(self.sizes)), len(self.sizes)))) \
                    if shuffle else len(self.fixed_batches)

    def _pack(self, order, first_fit=False):
        batches, remaining = [], []
        if first_fit:
            for idx in order:
                n = self.sizes[idx]
                for b, cap in enumerate(remaining):
                    if n <= cap:
                        batches[b].append(idx)
                        remaining[b] -= n
                        break
                else:
                    batches.append([idx])
                    remaining.append(self.batch_size - n)
        else:
            # Next-fit in the given order: fast, and with ~4 images per pregnancy
            # against a capacity of 128 it wastes almost nothing.
            cur, used = [], 0
            for idx in order:
                n = self.sizes[idx]
                if cur and used + n > self.batch_size:
                    batches.append(cur)
                    cur, used = [], 0
                cur.append(idx)
                used += n
            if cur:
                batches.append(cur)
        return batches

    def __iter__(self):
        if not self.shuffle:
            yield from (b.copy() for b in self.fixed_batches)
            return

        order = list(range(len(self.sizes)))
        random.shuffle(order)
        batches = self._pack(order)
        self._len = len(batches)
        yield from batches

    def __len__(self):
        return self._len
    
class DataSplits:
    def __init__(self, cfg, save_path, split_column='CPR_MOTHER', oversample_column='CPR_CHILD', cutoffs=[28,32,34,37]):
        self.split_column = split_column
        self.oversample_column = oversample_column
        self.oversample_ratio = cfg.data.oversample_ratio
        self.folds=cfg.data.folds
        self.cutoffs = sorted(cutoffs)
        
        if self.folds < 2:
            raise Exception(f"{self.folds} folds set, must be atleast 2")        

        if self.folds == 2:
            print('Warning: Only 2 folds selected, one fold will be used for validation and one for testing')
        
        test_df = pl.read_parquet(cfg.data.test_path)

        if cfg.data.train_path is not None:
            train_df = pl.read_parquet(cfg.data.train_path)
        else:
            train_df = pl.DataFrame(schema=test_df.schema)

        
        # test_df = pl.read_parquet(cfg.data.test_path).filter(pl.col("BIRTHDAY") >= pl.date(2018, 1, 1))

        # if cfg.data.train_path is not None:
        #     train_df = pl.read_parquet(cfg.data.train_path).filter(pl.col("BIRTHDAY") >= pl.date(2018, 1, 1))

        # else:
        #     train_df = pl.DataFrame(schema=test_df.schema)

        self.train_df = train_df.with_columns(pl.lit(-1, dtype=pl.Int64).alias("fold"))

        
        # Group GA cutoffs
        groups = test_df.group_by(self.split_column).agg(pl.col("GA").min().alias("GA"))

        ga_weeks = pl.col("GA") // 7

        expr = pl.lit(len(self.cutoffs))

        for i, cutoff in reversed(list(enumerate(self.cutoffs))):
            expr = (pl.when(ga_weeks < cutoff).then(i).otherwise(expr))

        groups = groups.with_columns(expr.alias("GA_group"))      
        # Distribute groups evenly within each GA group
        groups = (groups.with_columns(pl.int_range(pl.len())
                                      .shuffle().over("GA_group").alias("fold"))
                  .with_columns((pl.col("fold") % self.folds).alias("fold"))
                  .select([self.split_column, "fold"]))

        # Assign the group's fold to every row
        self.test_df = test_df.join(groups, on=self.split_column, how="left")
        
        #Check that self.split_column is in exactly one fold
        assert (self.test_df.group_by(self.split_column).agg(pl.col("fold").n_unique().alias("n_folds"))
                .filter(pl.col("n_folds") != 1).height == 0)
        
        self.save_distributions(save_path)
        
    def save_distributions(self, save_path):
        df = self.test_df.unique("CPR_CHILD")
        
        distributions = []
        
        for cutoff in self.cutoffs:
            inclusion = ((pl.col("GA") // 7 >= cutoff)
                         | (~pl.col("induced") & ~pl.col("c-section"))
                         | pl.col("pprom")
                         | (pl.col("c-section")
                            & (pl.col("c-section_during_birth") | pl.col("contractions_with_preterm_birth"))
                            & ~pl.col("induced")))
            
            counts = (df.filter(inclusion).group_by("fold").agg([pl.len().alias(f"n_{cutoff}"),
                                                                 (pl.col("GA") // 7 < cutoff).sum().alias(f"GA < {cutoff}")]))
            
            distributions.append(counts)
            
        fold_counts = distributions[0]
        
        for counts in distributions[1:]:
            fold_counts = fold_counts.join(counts, on="fold")

        fold_counts = fold_counts.sort("fold")
        
        fold_counts.write_csv(save_path + 'GA_distribution.csv')
            
        for fold in range(self.folds):
            test_df_fold = self.test_df.filter(pl.col("fold") == fold)

            test_df_fold.write_parquet(save_path + f"test_df_fold_{fold}.parquet")
        
        
    def get_split(self, fold, cfg):
        if not 0 <= fold < self.folds:
            raise Exception(f"Data only contains {self.folds} folds")

        test_df = self.test_df.filter(pl.col('fold') == fold)
        val_fold = (fold + 1) % self.folds
        val_df = self.test_df.filter(pl.col('fold') == val_fold)

        train_df = self.test_df.filter((pl.col('fold') != fold) & (pl.col('fold') != val_fold))
        train_df = pl.concat([self.train_df, train_df])
                
        for col in ["CPR_MOTHER", "CPR_CHILD", "file_path"]:
            overlap_test = (set(train_df[col].drop_nulls().unique()) & set(test_df[col].drop_nulls().unique()))
            overlap_val = (set(train_df[col].drop_nulls().unique()) & set(val_df[col].drop_nulls().unique()))
            if overlap_test:
                raise ValueError(f"{col}: contains {len(overlap_test)} overlaps in test/train. \n Examples: {list(overlap_test)[:10]}")
            if overlap_val:
                raise ValueError(f"{col}: contains {len(overlap_val)} overlaps in val/train. \n Examples: {list(overlap_val)[:10]}")

        norm_dict = {}

        for key in cfg.data.ehr_data + cfg.data.img_data:
            if isinstance(key, str):
                if key.lower() == 'treatment':
                    continue
                if key in ['physical_delta_x', 'physical_delta_y']:
                    norm_dict[key] = train_df[key].list.first().mean()
                else:
                    norm_dict[key] = train_df[key].mean()
        
            else:
                var_name = '_'.join(key)
                norm_dict[var_name] = train_df.select(pl.mean_horizontal([pl.col(k) for k in key])).to_series().mean()
          
        if self.oversample_ratio != 0:
            pregnancies = train_df.group_by(self.oversample_column).agg((pl.col("GA").min() // 7 < max(self.cutoffs)).alias("positive"))
        
            positives = pregnancies.filter(pl.col("positive"))
            negatives = pregnancies.filter(~pl.col("positive"))
        
            n_pos = len(positives)
            n_neg = len(negatives)
        
            if n_pos == 0 or n_neg == 0:
                raise Exception(f"Dataset contains {n_neg} negative and {n_pos} positive pregnancies")
        
            if n_pos != n_neg:
                if n_neg > n_pos:
                    minority = positives
                    n_minority = n_pos
                    n_majority = n_neg
                else:
                    minority = negatives
                    n_minority = n_neg
                    n_majority = n_pos
        
                if self.oversample_ratio == 'sqrt':
                    n_target = int(np.sqrt(n_majority * n_minority))
                else:
                    n_target = int(n_majority * self.oversample_ratio)
        
                extra = minority.select(self.oversample_column).sample(n=max(0, n_target - n_minority), with_replacement=True)
        
                # Give every sampled pregnancy a unique index
                extra = extra.with_row_index("_idx")
        
                # Duplicate all images belonging to each sampled pregnancy
                extra_df = extra.join(train_df, on=self.oversample_column, how="left")
        
                # Assign a new CPR_CHILD to each duplicated pregnancy
                extra_df = extra_df.with_columns(pl.concat_str([pl.col(self.oversample_column).cast(pl.String),
                                                                pl.lit("_"),
                                                                pl.col("_idx").cast(pl.String)]).alias(self.oversample_column)).drop("_idx")
        
                # Keep original pregnancies and append duplicates
                extra_df = extra_df.select(train_df.columns) #Put columns in correct order
                train_df = pl.concat([train_df, extra_df])

        if (cfg.data.batch_size % 4) != 0:
            print(f"Batch size not divisible by 4. Changing it from {cfg.data.batch_size} to {cfg.data.batch_size - (cfg.data.batch_size % 4)}")
        
        batch_size = cfg.data.batch_size - (cfg.data.batch_size % 4)
        val_test_batch_size = batch_size // 4
        
        TrainData = PreTermDataset(train_df, cfg, train=True, max_images=batch_size, normalization_dict=norm_dict)
        ValData = PreTermDataset(val_df, cfg, train=False, max_images=val_test_batch_size, normalization_dict=norm_dict)
        TestData = PreTermDataset(test_df, cfg, train=False, max_images=val_test_batch_size, normalization_dict=norm_dict)       
        
        norm_dicts = TrainData.get_mean_std()
        
        TrainBatchSampler = PregnancyBatchSampler(TrainData.image_counts, batch_size, shuffle=True)

        ValBatchSampler = PregnancyBatchSampler(ValData.image_counts, val_test_batch_size, shuffle=False)

        TestBatchSampler = PregnancyBatchSampler(TestData.image_counts, val_test_batch_size, shuffle=False)

        TrainLoader = DataLoader(TrainData,
                                 batch_sampler=TrainBatchSampler,
                                 pin_memory=True,
                                 drop_last=False,
                                 num_workers=cfg.data.workers,
                                 collate_fn=CollateFn(target_size=batch_size))
        
        ValLoader = DataLoader(ValData,
                               batch_sampler=ValBatchSampler,
                               pin_memory=False,
                               drop_last=False,
                               num_workers=cfg.data.workers,
                               collate_fn=CollateFn())

        TestLoader = DataLoader(TestData,
                                batch_sampler=TestBatchSampler,
                                pin_memory=False,
                                drop_last=False,
                                num_workers=cfg.data.workers,
                                collate_fn=CollateFn())
        
        return norm_dicts, TrainLoader, ValLoader, TestLoader
        