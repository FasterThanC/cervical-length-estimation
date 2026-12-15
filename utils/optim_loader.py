#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 13:55:55 2026

@author: jacob
"""
import torch
import math
from torch.optim.lr_scheduler import LambdaLR


def get_optimizer(model, cfg):
    if cfg.optimizer.type == "AdamW":
        optim = torch.optim.AdamW(decay_lr(model,
                                           head_lr=cfg.optimizer.lr,       
                                           backbone_lr=cfg.optimizer.backbone_lr,
                                           lr_decay=cfg.optimizer.lr_decay,
                                           weight_decay=cfg.optimizer.weight_decay),
                          lr=cfg.optimizer.lr,
                          betas=cfg.optimizer.adamw_params[0:2],
                          eps=cfg.optimizer.adamw_params[2])

    elif cfg.optimizer.type == "Muon":
        optim = torch.optim.Muon(model.parameters(),
                                 lr=cfg.optimizer.lr,
                                 weight_decay=cfg.optimizer.weight_decay)

    else:
        raise Exception(f"Optimizer {cfg.optimzier.type} not implemented")        
    
    return optim

def get_cosine_schedule_with_warmup(optimizer, cfg):
    frozen = cfg.training.vit_frozen_until
    warm = cfg.scheduler.num_warmup_steps             
    head_warm = 5   
    epochs = cfg.training.epochs
    cycles = cfg.scheduler.num_cycles                 
    floor = getattr(cfg.scheduler, 'head_min_factor', 0.0)  

    def cosine(t):
        t = min(max(t, 0.0), 1.0)
        return 0.5 * (1 + math.cos(math.pi * cycles * t))

    def head_lambda(e):                               
        if e < head_warm:
            return (e + 1) / max(1, head_warm)
        t = (e - head_warm) / max(1, epochs - head_warm)
        return floor + (1 - floor) * cosine(t)

    def bb_lambda(e):
        if e < frozen:
            return 0.0                                
        if e < frozen + warm:
            return (e - frozen + 1) / max(1, warm)    
        t = (e - frozen - warm) / max(1, epochs - frozen - warm)
        return cosine(t)

    lambdas = [bb_lambda if g['is_backbone'] else head_lambda
               for g in optimizer.param_groups]
    return LambdaLR(optimizer, lambdas)

def get_layer_id(sub_name, n_blocks):
    """sub_name is relative to model.vit_model"""
    if sub_name.startswith(('patch_embed', 'cls_token', 'pos_embed',
                            'register_tokens', 'mask_token')):
        return 0
    if sub_name.startswith('blocks.'):
        return int(sub_name.split('.')[1]) + 1
    return n_blocks + 1                       # final norm
    
def decay_lr(model, head_lr, backbone_lr, lr_decay, weight_decay):
    n_blocks = len(model.vit_model.blocks)
    prefix = 'vit_model.'
    groups = []
    for name, p in model.named_parameters():
        is_bb = name.startswith(prefix)
        if is_bb:
            lid = get_layer_id(name[len(prefix):], n_blocks)
            lr = backbone_lr * lr_decay ** (n_blocks + 1 - lid)
        else:
            lr = head_lr
        wd = weight_decay if (p.ndim > 1 and name.endswith('weight')) else 0.0
        groups.append({'params': [p], 'lr': lr, 'weight_decay': wd,
                       'is_backbone': is_bb})
    return groups