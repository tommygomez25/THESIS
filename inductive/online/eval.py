import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.utils import negative_sampling
from torch_geometric.nn import GATConv
from torch_geometric.nn import LSTMAggregation
from sklearn.metrics import roc_auc_score

import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv, SAGEConv

from ogb.linkproppred import PygLinkPropPredDataset, Evaluator

from logger import Logger

import time

import json
import os
from pathlib import Path
import random

def compute_auc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """
    Calcula a AUC (Area Under Curve) para link prediction,
    considerando as pontuações de arestas positivas e negativas.

    Args:
        pos_scores (torch.Tensor): Pontuações para arestas positivas. Shape: [N]
        neg_scores (torch.Tensor): Pontuações para arestas negativas. Shape: [M]

    Returns:
        float: Valor da AUC.
    """
    # Concatena todas as pontuações
    scores = torch.cat([pos_scores, neg_scores], dim=0).cpu().numpy()

    # Cria os rótulos: 1 para positivos, 0 para negativos
    labels = torch.cat([
        torch.ones_like(pos_scores),
        torch.zeros_like(neg_scores)
    ]).cpu().numpy()

    # Calcula a AUC
    auc = roc_auc_score(labels, scores)
    return auc

def eval_mrr(results):
    """
    Calculates the Mean Reciprocal Rank (MRR).

    Args:
        results (dict): A dictionary containing 'y_pred_pos' and 'y_pred_neg' tensors.
                        'y_pred_pos' (torch.Tensor): Predicted scores for positive edges.
                        'y_pred_neg' (torch.Tensor): Predicted scores for negative edges.

    Returns:
        float: The Mean Reciprocal Rank (MRR).
    """
    y_pred_pos = results['y_pred_pos']
    y_pred_neg = results['y_pred_neg']

    # Certifica-se de que os tensores estão na CPU para operações subsequentes
    y_pred_pos = y_pred_pos.cpu()
    y_pred_neg = y_pred_neg.cpu()

    # Adiciona uma dimensão para broadcast, se necessário (para comparar cada positivo com todos os negativos)
    # y_pred_pos: [num_pos_edges, 1]
    # y_pred_neg: [1, num_neg_edges]
    # Esta operação cria uma matriz de comparações [num_pos_edges, num_neg_edges]
    # onde cada elemento (i, j) é (y_pred_pos[i] > y_pred_neg[j]).
    # Onde a predição positiva é maior que a negativa, a comparação é True (1).
    # Onde não, é False (0).
    ranks = torch.sum(y_pred_neg >= y_pred_pos.unsqueeze(1), dim=1) + 1.0

    # Calcula o recíproco de cada rank
    reciprocal_ranks = 1.0 / ranks

    # Calcula a média dos recíprocos dos ranks
    mrr = torch.mean(reciprocal_ranks).item()

    return mrr
