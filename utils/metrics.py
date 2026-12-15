#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 16 12:03:57 2026

@author: jacob
"""

import torchmetrics.classification as tmc
import torchmetrics.regression as tmr
import polars as pl
import torch
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

class Metrics():
    def __init__(self, cfg, save_path, n_bootstrap=10000):
        self.epoch = 0
        self.fold = 0
        self.n_bootstrap = n_bootstrap
        self.save_path = Path(save_path)
        
        metric_fns = {'classification': self.get_metrics('classification'),
                      'regression': self.get_metrics('regression')}
        
        self.keys = []
        self.dfs = {}
        self.train_dfs = {}
        self.metric_fns = {}
        self.tracking_metrics = {}
        for task, task_cfgs in cfg.tasks.items():
            self.dfs[task] = {}
            self.train_dfs[task] = {}
            self.metric_fns[task] = {}
            self.tracking_metrics[task] = {}
            for task_cfg in task_cfgs:
                if task_cfg.get('compute_metrics', False):
                    var = task_cfg.variable
                    var = var if isinstance(var, str) else '_'.join(var)

                    if task_cfg.get('cutoffs'):
                        for cutoff in task_cfg.cutoffs:
                            var_temp = f'{var}_{cutoff}'
                            self.keys.append([task, var_temp, cutoff, task_cfg.metric_type])
                            self.dfs[task][var_temp] = []
                            self.train_dfs[task][var_temp] = []
                            self.metric_fns[task][var_temp] = metric_fns[task_cfg.metric_type]
                            self.tracking_metrics[task][var_temp] = task_cfg.tracking_metric

                    else:
                        self.keys.append([task, var, None, task_cfg.metric_type])
                        self.dfs[task][var] = []
                        self.train_dfs[task][var] = []
                        self.metric_fns[task][var] = metric_fns[task_cfg.metric_type]
                        self.tracking_metrics[task][var] = task_cfg.tracking_metric
              
        self.best_score = {}
        self.best_dfs = {}
        self.metric_history = {'train': {}, 'val': {}}
        self.test_preds = {}
        self.val_preds = {}
        for task, var, *_ in self.keys:
            self.best_score.setdefault(task, {})[var] = {'score': -float('inf'),
                                                         'threshold': None,
                                                         'epoch': -1}
            self.best_dfs.setdefault(task, {})[var] = None
            for p in ('train', 'val'):
                self.metric_history[p].setdefault(task, {})[var] = []
            self.test_preds.setdefault(task, {})[var] = []
            self.val_preds.setdefault(task, {})[var] = []

        self.metrics_path = Path(self.save_path) / "metrics"
        self.metrics_path.mkdir(parents=True, exist_ok=True)

        self.plot_path = Path(self.save_path) / "plots"
        self.plot_path.mkdir(parents=True, exist_ok=True)
        
        self.tasks = len(self.keys)
        self.task_counter = 0

        self.pred_path = Path(self.save_path) / "predictions" 
        (self.pred_path / "validation").mkdir(parents=True, exist_ok=True)


    def update(self, outputs, data, test=False):
        if test is False:
            keys = self.keys
        else:
            keys = [self.keys[self.task_counter - 1]]
        for task, var, cutoff, metric_type in keys:
            if metric_type == 'regression':
                base_var = var.rsplit(f"_{cutoff}", 1)[0] if cutoff is not None else var
                preds = outputs[task][base_var]['preds']
                labels = data['labels'][task][base_var]
                mask = data['masks'][task][base_var]
                
                if cutoff is not None:
                    mask = mask >= cutoff
            else:
                base_var = var
                preds = outputs[task][var]['preds']
                labels = data['labels'][task][base_var]
                mask = data['masks'][task][base_var]

            #Make img_paths pregnancy level
            img_paths = [[path for path, idx in zip(data['img_paths'], data['pregnancy_indices'].cpu().numpy()) if idx == i]
                         for i in range(len(data['IDs']))]

            df_data = pl.DataFrame({'CPR_CHILD': data['IDs'],
                                    'img_paths': img_paths,
                                    'preds': preds.flatten().cpu().numpy(),
                                    'labels': labels.flatten().cpu().numpy(),
                                    'treatment': data['treatment'],
                                    'fold': self.fold})
          
            if test:
                df_data = df_data.with_columns(pl.lit(self.best_score[task][var]['threshold']).alias('threshold'))
            
            mask = mask.flatten().cpu().numpy().astype(bool)
            df = df_data.filter(mask)

            if df.height > 0:
                self.dfs[task][var].append(df)
            


    def update_train(self, outputs, data):
        with torch.no_grad():
            for task, var, cutoff, metric_type in self.keys:
                if metric_type == 'regression':
                    base_var = var.rsplit(f'_{cutoff}', 1)[0] if cutoff is not None else var
                    preds = outputs[task][base_var]['preds']
                    labels = data['labels'][task][base_var]
                    mask = data['masks'][task][base_var]

                    if cutoff is not None:
                        mask = mask >= cutoff
                
                else:
                    base_var = var
                    preds = outputs[task][var]['preds']
                    labels = data['labels'][task][var]
                    mask = data['masks'][task][var]
        
                mask = mask.flatten().cpu().numpy().astype(bool)
                if not mask.any():
                    continue
        
                df = pl.DataFrame({'CPR_CHILD': data['IDs'],
                                   'preds': preds.detach().flatten().float().cpu().numpy(),
                                   'labels': labels.flatten().cpu().numpy(),
                                   'treatment': data['treatment'],
                                   'fold': self.fold}).filter(mask)
        
                if df.height > 0:
                    self.train_dfs[task][var].append(df)
                

    def log_epoch(self, train_loss, val_loss):
        losses = {}

        for t in train_loss:
            losses[f'train_loss_{t}'] = round(sum(train_loss[t]['loss']) / max(sum(train_loss[t]['count']), 1), 3)
            losses[f'val_loss_{t}'] = round(sum(val_loss[t]['loss']) / max(sum(val_loss[t]['count']), 1), 3)
            
        losses['train_loss'] = sum(value for key, value in losses.items() if key.startswith('train_loss_'))
        losses['val_loss'] = sum(value for key, value in losses.items() if key.startswith('val_loss_'))
        
        for task, var, cutoff, task_type in self.keys:
            metrics = {}
            metrics_df = {}
            for prefix, df in [('val', pl.concat(self.dfs[task][var])), ('train', pl.concat(self.train_dfs[task][var]))]:
                metrics[prefix] = {}
                preds = torch.tensor(df['preds'].to_numpy(), dtype=torch.float32)
                labels = torch.tensor(df['labels'].to_numpy(), dtype=torch.float32)
     
                for name, metric in self.metric_fns[task][var].items():
                    if task_type == 'regression':
                        if name == 'AUC':
                            temp_preds = -preds
                            temp_labels = (labels < cutoff).int()
                        elif name in ('Sensitivity', 'Specificity'):
                            temp_preds = (preds < cutoff).int()
                            temp_labels = (labels < cutoff).int()
                        else:
                            temp_preds = preds
                            temp_labels = labels
                    
                    else:
                        temp_preds = preds
                        temp_labels = labels
                    metric.reset()
                    output = metric(temp_preds, temp_labels)
                    
                    if isinstance(output, tuple):
                        metrics[prefix][name] = round(output[0].item(), 3)
                        metrics[prefix][f"{name}_cutoff"] = round(output[1].item(), 3)
                    else:
                        metrics[prefix][name] = round(output.item(), 3)
                if prefix == 'val':
                    if metrics[prefix][self.tracking_metrics[task][var]] > self.best_score[task][var]['score']:
                        self.best_score[task][var]['score'] = metrics[prefix][self.tracking_metrics[task][var]]
                        if 'SensAtSpec' in metrics[prefix].keys():
                            self.best_score[task][var]['threshold'] = metrics[prefix]['SensAtSpec_cutoff']
                        self.best_score[task][var]['epoch'] = self.epoch
                        temp_df = df.with_columns(pl.lit(self.best_score[task][var]['threshold']).alias('threshold'))
                        self.best_dfs[task][var] = temp_df
                temp_losses = {k: v for k, v in losses.items() if k.startswith(f'{prefix}_loss')}
                self.metric_history[prefix][task][var].append({'epoch': self.epoch,
                                                               **temp_losses,
                                                               **metrics[prefix]})
                
                metrics_df[prefix] = pl.DataFrame(self.metric_history[prefix][task][var])
            metrics_df['val'].write_csv(self.metrics_path / f"metrics_{task}_{var}_fold_{self.fold}.csv")
            metrics_df['train'].write_csv(self.metrics_path / f"train_metrics_{task}_{var}_fold_{self.fold}.csv")
    
            self.dfs[task][var] = []
            self.train_dfs[task][var] = []
                
            self.plot_metrics(metrics_df, task, var)
            
        self.epoch += 1
            

    def plot_metrics(self, metrics_df, task, var):
        val_df, train_df = metrics_df['val'], metrics_df['train']
    
        val_cols = val_df.columns
        loss_cols = [c for c in val_cols if c.startswith('val_loss')]
        metric_cols = [c for c in val_cols if c != 'epoch' and c not in loss_cols]
        
        cmap = plt.get_cmap('tab20')
        order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    
        val_epochs = val_df['epoch'].to_numpy()
        train_epochs = train_df['epoch'].to_numpy()
    
        fig, ax = plt.subplots(figsize=(12, 6))
        handles = []
    
        for i, col in enumerate(loss_cols + metric_cols):
            color = cmap(order[i % len(order)])
    
            ax.plot(val_epochs, val_df[col].to_numpy(), color=color, linestyle='-')
    
            t_col = col.replace('val_loss', 'train_loss', 1) if col in loss_cols else col
            if t_col in train_df.columns:
                ax.plot(train_epochs, train_df[t_col].to_numpy(), color=color, linestyle='--')
    
            label = col.replace('val_', '', 1) if col in loss_cols else col
            handles.append(plt.Line2D([0], [0], color=color, label=label))
    
        handles += [plt.Line2D([0], [0], color='k', linestyle='-', label='validation'),
                    plt.Line2D([0], [0], color='k', linestyle='--', label='train')]
    
        ax.set_title(f"Fold {self.fold} - {task} - {var}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_ylim(0, 1.05)
        ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=8)
        fig.tight_layout()
        fig.savefig(self.plot_path / f"Fold {self.fold} - {task} - {var}.png", dpi=300, bbox_inches='tight')
        plt.close(fig)
         
        
    def get_epoch(self):
        task, var, *_ = self.keys[self.task_counter]
        epoch = self.best_score[task][var]['epoch']
        self.task_counter += 1
        return epoch


    def log_fold(self):
        for task, var, cutoff, task_type in self.keys:
            df = pl.concat(self.dfs[task][var])

            if task_type == 'classification':
                df = df.with_columns((pl.col("preds") >= pl.col("threshold")).cast(pl.Int32).alias("preds_binary"),
                                     (pl.col("preds") + 0.5 - pl.col("threshold")).clip(0, 1).alias("preds_normalized"))
            if task_type == 'regression':
                df = df.with_columns((pl.col('preds') < cutoff).cast(pl.Int8).alias('preds_binary'),
                                     (-pl.col('preds')).alias('preds_normalized'))

            self.test_preds[task][var].append(df)

            pl.concat(self.test_preds[task][var]).write_parquet(self.pred_path / f"prediction_{task}_{var}.parquet")      
                    
        self.reset()
        self.fold += 1

    def reset(self):
        self.epoch = 0
        self.task_counter = 0
        for task, var, *_ in self.keys:
            path = self.pred_path / "validation" / f"val_metrics_{task}_{var}.parquet"
            self.val_preds[task][var].append(self.best_dfs[task][var])
            if self.fold != 0:
                df = pl.concat([pl.read_parquet(path), self.best_dfs[task][var]])
            else:
                df = self.best_dfs[task][var]
            
            df.write_parquet(path)
            
            self.dfs[task][var] = []
            self.train_dfs[task][var] = []
            self.best_score[task][var] = {'score': -float('inf'),
                                          'threshold': None,
                                          'epoch': -1}
            self.best_dfs[task][var] = None
            for p in ('train', 'val'):
                self.metric_history[p][task][var] = []
            

    def log_model(self):
        for task, var, cutoff, task_type in self.keys:
            df = pl.concat(self.val_preds[task][var])
            val_metrics = {}
            #Get validation metrics
            for pop, pop_df in [('All Births', df), ('Non-treated', df.filter(~pl.col('treatment')))]:
                if task_type == 'regression':
                    pop_df = pop_df.with_columns((pl.col('preds') < cutoff).cast(pl.Int8).alias('preds_binary'),
                                                 (-pl.col('preds')).alias('preds_normalized'))
                    
                else:
                    pop_df = pop_df.with_columns((pl.col('preds') - pl.col('threshold') + 0.5).clip(0, 1).alias('preds_normalized'),
                                                 (pl.col('preds') >= pl.col('threshold')).cast(pl.Int8).alias('preds_binary'))
                
                
                val_metrics[pop] = {'overall': {}, 'folds': {metric: [] for metric in self.metric_fns[task][var].keys()}}

                #Get overall metric
                for name, metric in self.metric_fns[task][var].items():
                    val_metrics[pop]['overall'][name] = self.calculate_metric(pop_df, name, metric, cutoff)
                    
                #Get fold level metrics
                for fold in pop_df['fold'].unique().to_list():
                    fold_df = pop_df.filter(pl.col('fold') == fold)
                    for name, metric in self.metric_fns[task][var].items():
                        val_metrics[pop]['folds'][name].append(self.calculate_metric(fold_df, name, metric, cutoff))

            self.plot_fold_variability(val_metrics, f"{task} - {var}")

            df = pl.concat(self.test_preds[task][var])
            test_metrics = {}
            #Get test metrics
            for pop, pop_df in [('All Births', df), ('Non-treated', df.filter(~pl.col('treatment')))]:
                test_metrics[pop] = {metric: {} for metric in self.metric_fns[task][var]}
                for name, metric in self.metric_fns[task][var].items():
                    res, ci_lower, ci_upper = self.calculate_metric(pop_df, name, metric, cutoff, calculate_CI=True)
                    test_metrics[pop][name]['overall'] = res
                    test_metrics[pop][name]['ci_lower'] = ci_lower
                    test_metrics[pop][name]['ci_upper'] = ci_upper

            report = []
            for pop in test_metrics:
                pop_df = df if pop == 'All Births' else df.filter(~pl.col('treatment'))

                n_preterm = (pop_df['labels'] < cutoff).sum()
                n_non_preterm = pop_df.height - n_preterm

                report.append(f"-- {pop} --\n"
                              f"\tPreterm births: {n_preterm}\n"
                              f"\tNon-preterm births: {n_non_preterm}\n"
                              f"\tTotal births: {pop_df.height}\n\n"
                              f"\tMetrics:\n")
            
                for name, result in test_metrics[pop].items():
                    val = val_metrics[pop]['overall'][name]

                    report.append(f"\t{name}: {result['overall']:.4f} "
                                  f"(95% CI: {result['ci_lower']:.4f}–{result['ci_upper']:.4f}) "
                                  f"(Validation: {val:.4f})\n")

                report.append('\n\n')
            report = "".join(report)
            
            with open(self.save_path / f"{task}_{var}.txt", "w") as f:
                f.write(report)
                
            
    def calculate_metric(self, df, name, metric, cutoff, calculate_CI=False):
        labels = torch.tensor(df['labels'].to_numpy(), dtype=torch.float32)

        if name in ['AUC', 'SensAtSpec']:
            preds = df['preds_normalized']
            labels = labels < cutoff
        elif name in ['Sensitivity', 'Specificity']:
            preds = df['preds_binary']
            labels = labels < cutoff
        else:
            preds = df['preds']
        
        metric.reset()
        output = metric(torch.tensor(preds.to_numpy(), dtype=torch.float32), labels)
        result = output[0].item() if isinstance(output, tuple) else output.item()
        
        if calculate_CI:
            ci_lower, ci_upper = self.calculate_CI(df, name, metric, cutoff)
            return result, ci_lower, ci_upper
        else:
            return result
    
    
    def calculate_CI(self, df, name, metric, cutoff):
        rng = np.random.default_rng()
        bootstrap_metrics = []
        counter = 0
        while len(bootstrap_metrics) < self.n_bootstrap:
            counter += 1
            #Break loop if we continue failing
            if counter > 2*self.n_bootstrap:
                return np.nan, np.nan

            indices = rng.choice(df.height, size=df.height, replace=True)
            bootstrap_df = df[indices]

            #Check if both labels are present
            if name in ['AUC', 'SensAtSpec', 'Sensitivity', 'Specificity']:
                binary_labels = bootstrap_df['labels'] < cutoff
                if binary_labels.sum() == 0 or binary_labels.sum() == bootstrap_df.height:
                    continue
            
            result = self.calculate_metric(bootstrap_df, name, metric, cutoff)
            bootstrap_metrics.append(result)
        
        ci_lower, ci_upper = np.percentile(bootstrap_metrics, [2.5, 97.5])
        
        return ci_lower, ci_upper
            
    
    def plot_fold_variability(self, metrics, figure_name):

        for pop, pop_metrics in metrics.items():
            metrics = list(pop_metrics['folds'].keys())
    
            mins = [np.min(pop_metrics['folds'][m]) for m in metrics]
            maxs = [np.max(pop_metrics['folds'][m]) for m in metrics]
            overall = [pop_metrics['overall'][m] for m in metrics]
    
            x = np.arange(len(metrics))
    
            fig, ax = plt.subplots(figsize=(max(6, len(metrics) * 1.2), 5))
    
            # Fold variability
            ax.vlines(x, mins, maxs, color='steelblue', linewidth=2)
            ax.scatter(x, mins, marker='_', color='steelblue', s=100)
            ax.scatter(x, maxs, marker='_', color='steelblue', s=100)
    
            # Overall metric
            ax.scatter(x, overall, color='steelblue', marker='o', s=50, zorder=3)
    
            ax.set_xticks(x)
            ax.set_xticklabels(metrics)
            ax.set_ylabel('Metric value')
            ax.set_xlabel('Metric')
            ax.set_title(f'Validation fold variability - {pop}')
            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=0.3)
    
            ax.legend(handles=[plt.Line2D([0], [0], color='steelblue', linewidth=2, label='Fold range'),
                               plt.Line2D([0], [0], marker='o', color='steelblue', linestyle='None', label='Overall')])
    
            fig.tight_layout()
    
            filename = f"{figure_name} - {pop}.png"
            fig.savefig(self.save_path / filename, dpi=300, bbox_inches='tight')
            plt.close(fig)

            
    def get_metrics(self, task_type, t=0.5):
        if task_type == 'classification':
            metrics = {'Sensitivity': tmc.Recall(task='binary', threshold=t),
                       'Specificity': tmc.Specificity(task='binary', threshold=t),
                       'SensAtSpec': tmc.SensitivityAtSpecificity(min_specificity=0.85, task='binary'),
                       'AUC': tmc.AUROC(task='binary')}
            
        elif task_type == 'regression':
            metrics = {'MSE': tmr.MeanSquaredError(),
                       'Sensitivity': tmc.Recall(task='binary', threshold=t),
                       'Specificity': tmc.Specificity(task='binary', threshold=t),
                       'AUC': tmc.AUROC(task='binary')}
            
        else:
            raise ValueError(f"Task type {task_type} not understood")
            
        return metrics
    
        
        