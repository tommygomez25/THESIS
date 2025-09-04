import random
import argparse
import pickle
import numpy as np
import networkx as nx

import torch
import torch.nn.functional as F
import torch_sparse
from torch import Tensor
from torch.nn import Linear
from torch.utils.data import DataLoader
from torch_geometric.utils import negative_sampling, to_networkx
from typing import Union, Tuple
from torch_geometric.typing import OptPairTensor, Adj, OptTensor, Size
from torch_sparse import SparseTensor, matmul
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.data import Data 

from logger import Logger

from eval import compute_auc,eval_mrr


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from ogb.linkproppred import PygLinkPropPredDataset, Evaluator

import time

import json
import os
from pathlib import Path
from utils import print_and_log

def save_results(args, run, total_time, train_mems, train_losses, train_online_losses,num_epochs_completed):
    results = {
        'model_type': 'SAGE-EDGE',
        'run' : run,
        'hidden_channels': args.hidden_channels,
        'num_samples': args.num_samples,
        'node_emb': args.node_emb,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'num_layers': args.num_layers,
        'dropout': args.dropout,
        'epochs': args.epochs,
        'eval_steps': args.eval_steps,
        'time_per_epoch': total_time,
        'train_memory': train_mems,
        'train_losses': train_losses,
        'train_online_losses' : train_online_losses,
        'num_epochs_completed': num_epochs_completed,
    }
    
    Path("results").mkdir(exist_ok=True)
    filename = f"results/ind_{results['model_type']}_h{args.hidden_channels}_l{args.num_layers}_run{run}.json"
    
    with open(filename, 'w') as f:
        json.dump(results, f)
    print(f"\nResults saved to {filename}!")

def setup_experiment_dir(init_nodes, online_node_edge_index, path_to_dataset,
                         init_train_epochs, num_online_steps, num_layers,
                         hidden_dim, node_emb_dim, init_lr, online_lr,
                         optim_wd, init_batch_size, online_batch_size):
    """
    Setup the experiment directory for saving results.
    """
    exp_dir = "./experiments"
    dir_name = (
            f"online_init_nodes_{len(init_nodes)}"
            f"_num_online_{len(online_node_edge_index)}"
            f"_{path_to_dataset.split('-')[2]}"
            f"_epochs_{init_train_epochs}_online_steps_{num_online_steps}"
            f"_layers_{num_layers}_hidden_dim_{hidden_dim}_node_dim_{node_emb_dim}"
            f"_init_lr_{init_lr}_online_lr_{online_lr}_optim_wd_{optim_wd}"
            f"_init_batch_size_{init_batch_size}_online_batch_size_{online_batch_size}"
        )
    exp_dir = os.path.join(exp_dir, dir_name)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir

def get_spd_matrix(G, S, nodes_to_update=None, max_spd=5):
    """Calcula SPD apenas para nodes_to_update (se especificado)"""
    max_node_index = max(G.nodes()) if G.nodes() else 0
    spd_matrix = np.zeros((max_node_index + 1, len(S)), dtype=np.float32)
    
    nodes_to_process = nodes_to_update if nodes_to_update is not None else G.nodes()
    
    for i, node_S in enumerate(S):
        try:
            lengths = nx.shortest_path_length(G, source=node_S)
            for node in nodes_to_process:
                spd_matrix[node, i] = min(lengths.get(node, max_spd), max_spd)
        except nx.NetworkXNoPath:
            for node in nodes_to_process:
                spd_matrix[node, i] = max_spd
                
    return spd_matrix

def calculate_new_edge_attr(spd_matrix, edge_index, node_mask):
    """Calcula novos atributos de aresta para as arestas afetadas"""
    edge_attr_new = spd_matrix[edge_index, :].mean(0)[:, node_mask].mean(2)
    a_max = torch.max(edge_attr_new, dim=0, keepdim=True)[0]
    a_min = torch.min(edge_attr_new, dim=0, keepdim=True)[0]
    return (edge_attr_new - a_min) / (a_max - a_min + 1e-6)

class SAGEConv(MessagePassing):
    r"""The GraphSAGE operator from the `"Inductive Representation Learning on
    Large Graphs" <https://arxiv.org/abs/1706.02216>`_ paper

    .. math::
        \mathbf{x}^{\prime}_i = \mathbf{W}_1 \mathbf{x}_i + \mathbf{W}_2 \cdot
        \mathrm{mean}_{j \in \mathcal{N(i)}} \mathbf{x}_j

    Args:
        in_channels (int or tuple): Size of each input sample. A tuple
            corresponds to the sizes of source and target dimensionalities.
        out_channels (int): Size of each output sample.
        normalize (bool, optional): If set to :obj:`True`, output features
            will be :math:`\ell_2`-normalized, *i.e.*,
            :math:`\frac{\mathbf{x}^{\prime}_i}
            {\| \mathbf{x}^{\prime}_i \|_2}`.
            (default: :obj:`False`)
        root_weight (bool, optional): If set to :obj:`False`, the layer will
            not add transformed root node features to the output.
            (default: :obj:`True`)
        bias (bool, optional): If set to :obj:`False`, the layer will not learn
            an additive bias. (default: :obj:`True`)
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`.
    """
    def __init__(self, in_channels: Union[int, Tuple[int, int]],
                 out_channels: int, normalize: bool = False,
                 root_weight: bool = True,
                 bias: bool = True, **kwargs):  # yapf: disable
        kwargs.setdefault('aggr', 'mean')
        super(SAGEConv, self).__init__(**kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalize = normalize
        self.root_weight = root_weight

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        self.lin_l = Linear(in_channels[0], out_channels, bias=bias)
        if self.root_weight:
            self.lin_r = Linear(in_channels[1], out_channels, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin_l.reset_parameters()
        if self.root_weight:
            self.lin_r.reset_parameters()


    def forward(self, x: Union[Tensor, OptPairTensor], edge_index: Adj,
                edge_attr: OptTensor = None, size: Size = None) -> Tensor:
        """"""
        if isinstance(x, Tensor):
            x: OptPairTensor = (x, x)

        # Node and edge feature dimensionalites need to match.
        if isinstance(edge_index, Tensor):
            assert edge_attr is not None
            assert x[0].size(-1) == edge_attr.size(-1)
        elif isinstance(edge_index, SparseTensor):
            assert x[0].size(-1) == edge_index.size(-1)

        # propagate_type: (x: OptPairTensor, edge_attr: OptTensor)
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, size=size)
        out = self.lin_l(out)

        x_r = x[1]
        if self.root_weight and x_r is not None:
            out += self.lin_r(x_r)

        if self.normalize:
            out = F.normalize(out, p=2., dim=-1)

        return out


    def message(self, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        return F.relu(x_j + edge_attr)


    def __repr__(self):
        return '{}({}, {})'.format(self.__class__.__name__, self.in_channels,
                                   self.out_channels)


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super(GraphSAGE,self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, out_channels))
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, adj_t, edge_attr, emb_ea):
        edge_attr = torch.mm(edge_attr, emb_ea)
        for conv in self.convs[:-1]:
            x = conv(x, adj_t, edge_attr)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t, edge_attr)
        return x


class LinkPredictor(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout):
        super(LinkPredictor, self).__init__()

        self.lins = torch.nn.ModuleList()
        self.lins.append(torch.nn.Linear(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
        self.lins.append(torch.nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()

    def forward(self, x_i, x_j):
        x = x_i * x_j
        for lin in self.lins[:-1]:
            x = lin(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return torch.sigmoid(x)


def train(model, predictor, edge_attr, x, emb_ea, adj_t, pos_train_edge, optimizer, batch_size):
    edge_index = adj_t

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(x.device)

    model.train()
    predictor.train()


    total_loss = total_examples = 0
    for perm in DataLoader(range(pos_train_edge.size(0)), batch_size, shuffle=True):
        optimizer.zero_grad()

        h = model(x, adj_t, edge_attr, emb_ea)

        edge = pos_train_edge[perm].t()

        pos_out = predictor(h[edge[0]], h[edge[1]])
        pos_loss = -torch.log(pos_out + 1e-15).mean()

        edge = negative_sampling(edge_index, num_nodes=x.size(0),
                                 num_neg_samples=perm.size(0), method='dense')

        neg_out = predictor(h[edge[0]], h[edge[1]])
        neg_loss = -torch.log(1 - neg_out + 1e-15).mean()

        loss = pos_loss + neg_loss
        loss.backward()

        #torch.nn.utils.clip_grad_norm_(x, 1.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)

        optimizer.step()

        num_examples = pos_out.size(0)
        total_loss += loss.item() * num_examples
        total_examples += num_examples

    mem = torch.cuda.max_memory_allocated(x.device) if torch.cuda.is_available() else 0
    return total_loss / total_examples, mem


@torch.no_grad()
def test(model, predictor, edge_attr, x, emb_ea, adj_t, split_edge, evaluator, batch_size):
    model.eval()
    predictor.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(x.device)

    h = model(x, adj_t, edge_attr, emb_ea)

    pos_train_edge = split_edge['eval_train']['edge'].to(x.device)
    pos_valid_edge = split_edge['valid']['edge'].to(x.device)
    neg_valid_edge = split_edge['valid']['edge_neg'].to(x.device)
    pos_test_edge = split_edge['test']['edge'].to(x.device)
    neg_test_edge = split_edge['test']['edge_neg'].to(x.device)

        # Avalia as arestas positivas do conjunto de treino
    pos_train_preds = []
    for perm in DataLoader(range(pos_train_edge.size(0)), batch_size):
        edge = pos_train_edge[perm].t()
        pos_train_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    pos_train_pred = torch.cat(pos_train_preds, dim=0) # Concatena as predições dos lotes

    pos_valid_preds = []
    for perm in DataLoader(range(pos_valid_edge.size(0)), batch_size):
        edge = pos_valid_edge[perm].t()
        pos_valid_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    pos_valid_pred = torch.cat(pos_valid_preds, dim=0)

    neg_valid_preds = []
    for perm in DataLoader(range(neg_valid_edge.size(0)), batch_size):
        edge = neg_valid_edge[perm].t()
        neg_valid_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    neg_valid_pred = torch.cat(neg_valid_preds, dim=0)

    pos_test_preds = []
    for perm in DataLoader(range(pos_test_edge.size(0)), batch_size):
        edge = pos_test_edge[perm].t()
        pos_test_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    pos_test_pred = torch.cat(pos_test_preds, dim=0)

    neg_test_preds = []
    for perm in DataLoader(range(neg_test_edge.size(0)), batch_size):
        edge = neg_test_edge[perm].t()
        neg_test_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    neg_test_pred = torch.cat(neg_test_preds, dim=0)

    # validation loss
    valid_preds = torch.cat([pos_valid_pred, neg_valid_pred], dim=0)
    valid_labels = torch.cat([torch.ones_like(pos_valid_pred), torch.zeros_like(neg_valid_pred)], dim=0)
    valid_loss = F.binary_cross_entropy(valid_preds, valid_labels)
    print(f'Validation Loss: {valid_loss:.4f}')

    auc = compute_auc(pos_test_pred, neg_test_pred)
    print(f'Test AUC: {auc:.4f}')

    results = {}
    for K in [20, 50, 100]:
        evaluator.K = K
        train_hits = evaluator.eval({
            'y_pred_pos': pos_train_pred,
            'y_pred_neg': neg_valid_pred,
        })[f'hits@{K}']
        valid_hits = evaluator.eval({
            'y_pred_pos': pos_valid_pred,
            'y_pred_neg': neg_valid_pred,
        })[f'hits@{K}']
        test_hits = evaluator.eval({
            'y_pred_pos': pos_test_pred,
            'y_pred_neg': neg_test_pred,
        })[f'hits@{K}']

        results[f'Hits@{K}'] = (train_hits,valid_hits, test_hits)

    mem = torch.cuda.max_memory_allocated(x.device) if torch.cuda.is_available() else 0

    return results, mem, valid_loss.item(), auc

def online_test(model, predictor, emb, edge_index, pos_edges, neg_edges, batch_size, emb_ea, edge_attr):
    model.eval()
    predictor.eval()

    with torch.no_grad():
        pos_preds = []
        for edge_id in DataLoader(range(pos_edges.size(0)), batch_size, shuffle=False, drop_last=False):
            h = model(emb, edge_index, edge_attr, emb_ea) 
            edge = pos_edges[edge_id].t()
            pred = predictor(h[edge[0]], h[edge[1]])
            pred = pred.squeeze(-1)
            pos_preds += [pred.cpu()]
        pos_pred = torch.cat(pos_preds, dim=0)

        neg_preds_all_samples = []
        for edge_id in DataLoader(range(neg_edges.size(0)), batch_size, shuffle=False, drop_last=False):
            h = model(emb, edge_index, edge_attr, emb_ea) 
            edge = neg_edges[edge_id].t()
            pred = predictor(h[edge[0]], h[edge[1]])
            pred = pred.squeeze(-1)
            neg_preds_all_samples += [pred.cpu()]
        
        neg_pred_all_samples = torch.cat(neg_preds_all_samples, dim=0)
        
        num_pos_edges = pos_pred.size(0)
        num_neg_total = neg_pred_all_samples.size(0)

        print(f"Number of positive edges: {num_pos_edges}")
        print(f"Number of negative samples: {num_neg_total}")

        if num_neg_total % num_pos_edges != 0:
            print("Warning: The total number of negative samples is not a perfect multiple of positive edges.")
            print("This might lead to incorrect MRR calculation if negative samples are not pre-structured per positive edge.")
            num_neg_samples_per_pos_edge = 500 
        else:
            num_neg_samples_per_pos_edge = num_neg_total // num_pos_edges
            print(f"Detected {num_neg_samples_per_pos_edge} negative samples per positive edge.")

        try:
            neg_pred_mrr_tensor = neg_pred_all_samples.view(num_pos_edges, num_neg_samples_per_pos_edge)
        except RuntimeError as e:
            print(f"Error reshaping negative predictions for MRR: {e}")
            print(f"Expected shape: ({num_pos_edges}, {num_neg_samples_per_pos_edge}) but got flat tensor of size {num_neg_total}.")
            print("MRR calculation might be incorrect or skipped.")
            neg_pred_mrr_tensor = None
    
    auc = compute_auc(pos_pred, neg_pred_all_samples)

    y_true = torch.cat([
            torch.ones(pos_pred.size(0)),  # Labels 1 para arestas positivas
            torch.zeros(neg_pred_all_samples.size(0))  # Labels 0 para arestas negativas
        ]).numpy()
        
    y_score = torch.cat([pos_pred, neg_pred_all_samples]).numpy()
    
    # Convert probabilities to binary predictions (0 or 1) usando threshold 0.5
    y_pred = (y_score >= 0.5).astype(int)
    
    # Calcular F1-score
    f1 = f1_score(y_true, y_pred)


    evaluator_ddi_style = Evaluator(name='ogbl-ddi')
    hits_at_20 = evaluator_ddi_style.eval({
        'y_pred_pos': pos_pred,
        'y_pred_neg': neg_pred_all_samples,
    })['hits@20']

    evaluator_citation2 = Evaluator(name='ogbl-citation2')
    mrr_val = float('nan')
    if neg_pred_mrr_tensor is not None:
        mrr_list = evaluator_citation2.eval({
            'y_pred_pos': pos_pred,
            'y_pred_neg': neg_pred_mrr_tensor,
        })['mrr_list']
        mrr_val = mrr_list.mean().item()

    metrics = {
        'mrr': mrr_val,
        'hits_at_20': hits_at_20,
        'auc': auc,
        'f1_score': f1,
    }

    # gerar 500 negatives para cada aresta positiva, ver iswso caom calama

    return metrics

def online_train(model, predictor, emb, edge_index, pos_train_edge, neg_train_edges,
                batch_size, optimizer, device, emb_ea, edge_attr):
    model.train()
    predictor.train()

    total_loss = total_examples = 0
    for edge_id in DataLoader(range(pos_train_edge.size(0)), batch_size, shuffle=True):
        optimizer.zero_grad()

        h = model(emb, edge_index, edge_attr, emb_ea)

        pos_edge = pos_train_edge[edge_id].t()
        pos_pred = predictor(h[pos_edge[0]], h[pos_edge[1]])
        pos_loss = -torch.log(pos_pred + 1e-15).mean()

        neg_idx = np.random.choice(len(neg_train_edges), edge_id.size(0), replace=False)
        neg_edge = neg_train_edges[torch.from_numpy(neg_idx).to(device)].t()
        neg_pred = predictor(h[neg_edge[0]], h[neg_edge[1]])
        neg_loss = -torch.log(1 - neg_pred + 1e-15).mean()

        loss = pos_loss + neg_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * pos_pred.size(0)
        total_examples += pos_pred.size(0)

    mem = torch.cuda.max_memory_allocated(device) if torch.cuda.is_available() else 0
    return total_loss / total_examples, mem


def main():
    parser = argparse.ArgumentParser(description='Link_Pred_DDI')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--num_samples', type=int, default=5)
    parser.add_argument('--node_emb', type=int, default=256)
    parser.add_argument('--hidden_channels', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=64 * 1024)
    parser.add_argument('--online_batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--online_lr', type=float, default=0.001)
    parser.add_argument('--optim_wd', type=float, default=0.0)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--log_steps', type=int, default=1)
    parser.add_argument('--eval_steps', type=int, default=1)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--online_steps', type=int, default=10, 
                        help='Number of gradient steps for online learning.')
    parser.add_argument('--data_path', type=str,
                    default='./dataset/online_init_3841-online_nodes_160-split_0.4_0.4_0.1_0.1-seed_0.pkl',
                    help='Path to data .pkl file')
    parser.add_argument('--node_dim', type=int, default=256,
                        help='Embedding dimension for nodes')                    
    args = parser.parse_args()
    print(args)

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    print(f'Using device: {device}')

    with open(args.data_path, 'rb') as f:
        dataset = pickle.load(f)

    init_nodes = dataset['init_nodes'].to(device)
    init_edge_index = dataset['init_edge_index'].to(device).to(torch.int64)
    init_pos_train = init_edge_index[:, ::2]
    online_node_edge_index = dataset['online']

    exp_dir = setup_experiment_dir(init_nodes, online_node_edge_index,
                                    args.data_path, args.epochs, args.online_steps,
                                    args.num_layers, args.hidden_channels,
                                    args.node_dim, args.lr, args.online_lr,
                                    args.optim_wd, args.batch_size,
                                    args.online_batch_size)
    model_dir = os.path.join(exp_dir, 'checkpoints')
    logs_dir = os.path.join(exp_dir, 'logs')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    logfile_path = os.path.join(logs_dir, 'log.txt')
    resfile_val = os.path.join(logs_dir, 'res_val.pkl')
    resfile_test = os.path.join(logs_dir, 'res_test.pkl')
    logfile = open(logfile_path, 'a' if os.path.isfile(logfile_path) else 'w', buffering=1)
    logfile.write(f"Run {args.runs}\n")
    logfile.write(f"Hidden channels: {args.hidden_channels}\n")
    logfile.write(f"Num layers: {args.num_layers}\n")
    logfile.write(f"Dropout: {args.dropout}\n")
    logfile.write(f"Batch size: {args.batch_size}\n")
    logfile.write(f"Online batch size: {args.online_batch_size}\n")
    logfile.write(f"Learning rate: {args.lr}\n")
    logfile.write(f"Epochs: {args.epochs}\n")
    logfile.write(f"Online steps: {args.online_steps}\n")
    logfile.write(f"Eval steps: {args.eval_steps}\n")                                      
    #dataset = PygLinkPropPredDataset(name='ogbl-ddi')
    #data = dataset[0]
    #edge_index = data.edge_index.to(device)

    #split_edge = dataset.get_edge_split()

    # We randomly pick some training samples that we want to evaluate on:
    #torch.manual_seed(12345)
    #idx = torch.randperm(split_edge['train']['edge'].size(0))
    #idx = idx[:split_edge['valid']['edge'].size(0)]
    #split_edge['eval_train'] = {'edge': split_edge['train']['edge'][idx]}
    
    model = GraphSAGE(args.node_emb, args.hidden_channels, args.hidden_channels,
                      args.num_layers, args.dropout).to(device)
    logfile.write(f"Model: SAGE-EGE\n")

    emb = torch.nn.Embedding(len(init_nodes) + max(online_node_edge_index) + 1
                                , args.node_emb).to(device)
    emb_ea = torch.nn.Embedding(args.num_samples, args.node_emb).to(device)
    predictor = LinkPredictor(args.hidden_channels, args.hidden_channels, 1,
                              args.num_layers+1, args.dropout).to(device)

    print('Number of parameters:',
          sum(p.numel() for p in list(model.parameters()) +
          list(predictor.parameters()) + list(emb.parameters()) + list(emb_ea.parameters())))

    np.random.seed(0)
    edge_index_np = init_edge_index.cpu().numpy()
    nx_graph = nx.Graph()
    nx_graph.add_edges_from(edge_index_np.T)
    
    node_mask = []
    for _ in range(args.num_samples):
        node_mask.append(np.random.choice(500, size=200, replace=False))
    node_mask = np.array(node_mask)
    node_subset = np.random.choice(nx_graph.number_of_nodes(), size=500, replace=False)
    spd = get_spd_matrix(G=nx_graph, S=node_subset, max_spd=5)
    spd = torch.Tensor(spd).to(device)

    edge_attr = spd[init_edge_index, :].mean(0)[:, node_mask].mean(2)

    a_max = torch.max(edge_attr, dim=0, keepdim=True)[0]
    a_min = torch.min(edge_attr, dim=0, keepdim=True)[0]
    edge_attr = (edge_attr - a_min) / (a_max - a_min + 1e-6)

    evaluator = Evaluator(name='ogbl-ddi')
    loggers = {
        'Hits@20': Logger(args.runs, args),
        'Hits@50': Logger(args.runs, args),
        'Hits@100': Logger(args.runs, args),
    }

    for run in range(args.runs):
        random.seed(run)
        torch.manual_seed(run)
        torch.nn.init.xavier_uniform_(emb.weight)
        torch.nn.init.xavier_uniform_(emb_ea.weight)
        model.reset_parameters()
        predictor.reset_parameters()
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(emb.parameters()) +
            list(emb_ea.parameters()) + list(predictor.parameters()), lr=args.lr)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',                # Queremos minimizar a validation loss
            factor=0.5,                # Multiplica LR por 0.5
            patience=args.patience,   # Número de epochs sem melhora até reduzir LR
            min_lr=args.min_lr,       # Não desce abaixo disto
        )

        run_time = []
        run_train_mems = 0
        run_test_mems = 0
        run_train_losses_temp = []
        run_train_losses_online_temp = []
        num_epochs_completed = 0
        best_auc = 0.0
        
        best_val_loss = float('inf')
        patience = args.patience
        bad_epochs = 0
        min_lr = args.min_lr
        num_epochs_completed = 0

        for epoch in range(1, 1 + args.epochs):
            start_time = time.time()

            loss, train_mem = train(model, predictor, edge_attr, emb.weight[:len(init_nodes)], emb_ea.weight, init_edge_index,  init_pos_train.T,
                         optimizer, args.batch_size)
            print(f'Loss: {loss}')
            run_train_mems = train_mem # Memória máxima alocada na GPU durante o treino

            epoch_time = time.time() - start_time
            run_time.append(epoch_time) # Tempo de execução do epoch

            run_train_losses_temp.append(loss) # Perda média do epoch
            
            torch.cuda.empty_cache()

        optimizer = torch.optim.Adam(
            list(predictor.parameters()) + list(emb.parameters()) + list(emb_ea.parameters()),
            lr=args.online_lr, weight_decay=args.optim_wd
            )   

        curr_edge_index = init_edge_index
        curr_nodes = init_nodes
        

        node_metrics = {
            'mrr': [],
            'hits_at_20': [],
            'auc':[],
            'f1_score': [],
        }

        for n_id, split in online_node_edge_index.items():
            train_msg, train_sup, train_neg = split['train_msg'], split['train_sup'], split['train_neg']
            valid, valid_neg = split['valid'], split['valid_neg']
            test, test_neg = split['test'], split['test_neg']
            # Move to device
            train_msg, train_sup, train_neg = [x.to(device) for x in [train_msg, train_sup, train_neg]]
            valid, valid_neg = [x.to(device) for x in [valid, valid_neg]]
            test, test_neg = [x.to(device) for x in [test, test_neg]]

            new_edges = split['train_msg'].cpu().numpy().T
            for edge in new_edges.T:
                nx_graph.add_edge(edge[0], edge[1])
            
            # Update graph with new node
            curr_edge_index = torch.cat((curr_edge_index, train_msg.T), dim=1)

            # Add new node to list of curr_nodes
            curr_nodes = torch.cat((curr_nodes, torch.as_tensor([n_id], device=device)))

            # Create new embedding for n_id with warm start
            with torch.no_grad():
                emb.weight[n_id] = emb.weight[curr_nodes].mean(dim=0)

            # Update edge_attr for the new node
            nodes_to_update = list(nx_graph.neighbors(n_id)) + [n_id]
            spd_partial = get_spd_matrix(nx_graph, node_subset, nodes_to_update)
            spd_partial = torch.Tensor(spd_partial).to(device)

            affected_edges = ((curr_edge_index[0] == n_id) | 
                            (curr_edge_index[1] == n_id)).nonzero().squeeze()
            if affected_edges.dim() > 0:
                new_edge_attr = calculate_new_edge_attr(
                    spd_partial, curr_edge_index[:, affected_edges], node_mask)
                edge_attr = torch.cat([edge_attr, new_edge_attr], dim=0)
            
            
            for step in range(args.online_steps):
                loss, mem = online_train(
                    model, predictor, emb.weight[:n_id+1], curr_edge_index,
                    train_sup, train_neg, args.online_batch_size, optimizer,
                    device, emb_ea.weight, edge_attr
                )
                
                run_train_losses_online_temp.append(loss)

                print_and_log(logfile, f"Step {step + 1}/{args.online_steps}, Loss: {loss:.4f}")
            
            # save model checkpoint
            torch.save(model.state_dict(), os.path.join(model_dir, f"online_id:{n_id}_model.pt"))
            torch.save(emb.state_dict(), os.path.join(model_dir, f"online_id:{n_id}_emb.pt"))
            torch.save(predictor.state_dict(), os.path.join(model_dir, f"online_id:{n_id}_lp.pt"))

            # Test the model
            valid_metrics = online_test(
                model, predictor, emb.weight[:n_id + 1], curr_edge_index,
                valid, valid_neg, args.online_batch_size, emb_ea.weight, edge_attr
            )

            
            test_metrics = online_test(
                model, predictor, emb.weight[:n_id + 1], curr_edge_index,
                test, test_neg, args.online_batch_size, emb_ea.weight, edge_attr
            )

            for metric in node_metrics.keys():
                node_metrics[metric].append(test_metrics[metric])

            print_and_log(logfile, f"Node {n_id} Validation Metrics:")
            print_and_log(logfile, f"MRR: {valid_metrics['mrr']:.4f}, Hits@20: {valid_metrics['hits_at_20']:.4f}")
            print_and_log(logfile, f"AUC: {valid_metrics['auc']:.4f}")
            print_and_log(logfile, f"F1 Score: {valid_metrics['f1_score']:.4f}")


            print_and_log(logfile, f"\nNode {n_id} Test Metrics:")
            print_and_log(logfile, f"MRR: {test_metrics['mrr']:.4f}, Hits@20: {test_metrics['hits_at_20']:.4f}")
            print_and_log(logfile, f"AUC: {test_metrics['auc']:.4f}")
            print_and_log(logfile, f"F1 Score: {test_metrics['f1_score']:.4f}")
            
        avg_metrics = {k: sum(v)/len(v) for k, v in node_metrics.items()}
        os.makedirs(os.path.join(logs_dir, 'results'), exist_ok=True)
        avg_metrics_filename = os.path.join(logs_dir, f'results/SAGE-EDGE_avg_metrics_run{run}.json')
        with open(avg_metrics_filename, 'w') as f:
            json.dump(avg_metrics, f)
        print(f"Average metrics saved to {avg_metrics_filename}")

        save_results(args, run, run_time,run_train_mems,run_train_losses_temp, 
        run_train_losses_online_temp, num_epochs_completed)


if __name__ == "__main__":
    main()