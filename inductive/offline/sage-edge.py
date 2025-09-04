import random
import argparse
import numpy as np
import networkx as nx
import pandas as pd
from sklearn.model_selection import train_test_split
import os

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear
from torch.utils.data import DataLoader
from torch_geometric.utils import negative_sampling, to_undirected, to_networkx
from torch_geometric.typing import OptPairTensor, Adj, OptTensor, Size
from torch_geometric.nn.conv import MessagePassing
from typing import Union, Tuple
from torch_sparse import SparseTensor, matmul
from sklearn.metrics import roc_auc_score, average_precision_score

from ogb.linkproppred import PygLinkPropPredDataset, Evaluator

import time
import json
from pathlib import Path

def save_results(args, run, total_time, train_mems, test_mems, test_hits, train_losses, valid_losses, 
                 num_epochs_completed, train_hits, best_auc, list_of_test_hits, list_of_train_hits, average_precision):
    results = {
        'model_type': 'SAGE-EDGE',
        'run': run,
        'hidden_channels': args.hidden_channels,
        'num_samples': args.num_samples,
        'node_emb': args.node_emb,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'num_layers': args.num_layers,
        'dropout': args.dropout,
        'epochs': args.epochs,
        'eval_steps': args.eval_steps,
        'mode': args.mode,
        'time_per_epoch': total_time,
        'train_memory': train_mems,
        'test_memory': test_mems,
        'hits20': test_hits,
        'train_losses': train_losses,
        'valid_losses': valid_losses,
        'num_epochs_completed': num_epochs_completed,
        'train_hits': train_hits,
        'best_auc': best_auc,
        'average_precision': average_precision,
        'list_of_test_hits': list_of_test_hits,
        'list_of_train_hits': list_of_train_hits,
    }
    
    Path(args.path).mkdir(parents=True, exist_ok=True)
    filename =  f"{args.path}/{results['model_type']}_h{args.hidden_channels}_l{args.num_layers}_d{args.dropout}_run{run}.json"
    
    with open(filename, 'w') as f:
        json.dump(results, f)
    print(f"\nResults saved to {filename}!")

def get_spd_matrix(G, S, max_spd=5):
    spd_matrix = np.zeros((G.number_of_nodes(), len(S)), dtype=np.float32)
    for i, node_S in enumerate(S):
        for node, length in nx.shortest_path_length(G, source=node_S).items():
            spd_matrix[node, i] = min(length, max_spd)
    return spd_matrix

class SAGEConv(MessagePassing):
    def __init__(self, in_channels: Union[int, Tuple[int, int]],
                 out_channels: int, normalize: bool = False,
                 root_weight: bool = True,
                 bias: bool = True, **kwargs):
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
        if isinstance(x, Tensor):
            x: OptPairTensor = (x, x)

        if isinstance(edge_index, Tensor):
            assert edge_attr is not None
            assert x[0].size(-1) == edge_attr.size(-1)
        elif isinstance(edge_index, SparseTensor):
            assert x[0].size(-1) == edge_index.size(-1)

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

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super(GraphSAGE, self).__init__()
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
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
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

def train(model, predictor, edge_attr, x, emb_ea, adj_t, split_edge, optimizer, batch_size):
    model.train()
    predictor.train()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(x.device)

    pos_train_edge = split_edge['train']['edge'].to(x.device)
    total_loss = total_examples = 0
    
    for perm in DataLoader(range(pos_train_edge.size(0)), batch_size, shuffle=True):
        optimizer.zero_grad()

        h = model(x, adj_t, edge_attr, emb_ea)
        edge = pos_train_edge[perm].t()

        pos_out = predictor(h[edge[0]], h[edge[1]])
        pos_loss = -torch.log(pos_out + 1e-15).mean()

        edge = negative_sampling(adj_t, num_nodes=x.size(0),
                               num_neg_samples=perm.size(0), method='dense')

        neg_out = predictor(h[edge[0]], h[edge[1]])
        neg_loss = -torch.log(1 - neg_out + 1e-15).mean()

        loss = pos_loss + neg_loss
        loss.backward(retain_graph=True)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(emb_ea, 1.0)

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
    pos_valid_edge = split_edge['valid']['edge_test'].to(x.device)
    neg_valid_edge = split_edge['valid']['edge_neg_test'].to(x.device)
    pos_test_edge = split_edge['test']['edge_test'].to(x.device)
    neg_test_edge = split_edge['test']['edge_neg_test'].to(x.device)

    pos_train_preds = []
    for perm in DataLoader(range(pos_train_edge.size(0)), batch_size):
        edge = pos_train_edge[perm].t()
        pos_train_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    pos_train_pred = torch.cat(pos_train_preds, dim=0)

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

    valid_preds = torch.cat([pos_valid_pred, neg_valid_pred], dim=0)
    valid_labels = torch.cat([torch.ones_like(pos_valid_pred), torch.zeros_like(neg_valid_pred)], dim=0)
    valid_loss = F.binary_cross_entropy(valid_preds, valid_labels)

    y_pred_pos_list = list(np.array(pos_test_pred))
    y_pred_neg_list = list(np.array(neg_test_pred).flatten())
    auc = roc_auc_score([1] * len(y_pred_pos_list) + [0] * len(y_pred_neg_list),
                         y_pred_pos_list + y_pred_neg_list)
    auprc = average_precision_score([1] * len(y_pred_pos_list) + [0] * len(y_pred_neg_list),
                                   y_pred_pos_list + y_pred_neg_list)

    results = {}
    for K in [10, 20, 30]:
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
        results[f'Hits@{K}'] = (train_hits, valid_hits, test_hits)

    mem = torch.cuda.max_memory_allocated(x.device) if torch.cuda.is_available() else 0
    return results, mem, valid_loss.item(), auc, auprc

def check_cross_split_connections(split_edge, pos_train_nodes, pos_val_nodes, pos_test_nodes):
    train_nodes = set(pos_train_nodes)
    val_nodes = set(pos_val_nodes)
    test_nodes = set(pos_test_nodes)

    val_edges = split_edge['valid']['edge_eval'].numpy()
    val_cross_edges = 0
    for u, v in val_edges:
        if (u in train_nodes and v in val_nodes) or (v in train_nodes and u in val_nodes):
            val_cross_edges += 1

    test_edges = split_edge['test']['edge_eval'].numpy()
    test_cross_edges = 0
    for u, v in test_edges:
        if (u in train_nodes and v in test_nodes) or (v in train_nodes and u in test_nodes):
            test_cross_edges += 1

    val_connected_to_train = {u for u, v in val_edges if u in train_nodes or v in train_nodes}
    val_isolated = val_nodes - val_connected_to_train

    test_connected_to_train = {u for u, v in test_edges if u in train_nodes or v in train_nodes}
    test_isolated = test_nodes - test_connected_to_train

    print("\n--- Cross-Split Connection Analysis ---")
    print(f"Validation edges connecting new nodes to training: {val_cross_edges}/{len(val_edges)}")
    print(f"Test edges connecting new nodes to training: {test_cross_edges}/{len(test_edges)}")
    print(f"Isolated validation nodes: {len(val_isolated)}/{len(val_nodes)}")
    print(f"Isolated test nodes: {len(test_isolated)}/{len(test_nodes)}")

    return {
        "val_cross_edges": val_cross_edges,
        "test_cross_edges": test_cross_edges,
        "val_isolated": val_isolated,
        "test_isolated": test_isolated,
    }

def main():
    parser = argparse.ArgumentParser(description='OGBL-DDI with Edge Features and Inductive Learning')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--num_samples', type=int, default=5)
    parser.add_argument('--node_emb', type=int, default=256)
    parser.add_argument('--hidden_channels', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--batch_size', type=int, default=64 * 1024)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--log_steps', type=int, default=1)
    parser.add_argument('--eval_steps', type=int, default=1)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--mode', type=str, default='semi', choices=['semi', 'full'])
    parser.add_argument('--emb_file', type=str, default='drug_smiles_embeddings_chemberta.pt',
                       help='Path to drug SMILES embeddings file')
    parser.add_argument('--path', type=str, default='results/with_smiles/chemberta',
                       help='Path to save results')
    args = parser.parse_args()
    print(args)

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    
    dataset = PygLinkPropPredDataset(name='ogbl-ddi')
    data = dataset[0]
    split_edge = dataset.get_edge_split()

    if args.path != 'results/no_features':
        embedding = torch.load(args.emb_file, map_location='cpu').to(device)
        project = torch.nn.Linear(embedding.size(-1), args.hidden_channels).to(device)
        x = project(embedding)
    else:
        emb = torch.nn.Embedding(data.num_nodes, args.hidden_channels).to(device)
        torch.nn.init.xavier_uniform_(emb.weight)
        x = emb.weight

    # Inductive node splitting
    pos_train_edge = split_edge['train']['edge'].to(device).cpu()
    pos_val_edge = split_edge['valid']['edge'].to(device).cpu()
    neg_val_edge = split_edge['valid']['edge_neg'].to(device).cpu()
    pos_test_edge = split_edge['test']['edge'].to(device).cpu()
    neg_test_edge = split_edge['test']['edge_neg'].to(device).cpu()

    all_edges_df = pd.concat([
        pd.DataFrame(pos_train_edge.numpy()), 
        pd.DataFrame(pos_val_edge.numpy()),
        pd.DataFrame(pos_test_edge.numpy())
    ])
    all_nodes = list(set(all_edges_df[0].tolist()).union(set(all_edges_df[1].tolist())))

    pos_train_nodes, pos_val_test_nodes = train_test_split(all_nodes, test_size=0.2, random_state=71139)
    pos_val_nodes, pos_test_nodes = train_test_split(pos_val_test_nodes, test_size=0.5, random_state=55054)

    train_edges = all_edges_df[
        all_edges_df[0].isin(pos_train_nodes) & 
        all_edges_df[1].isin(pos_train_nodes)
    ]
    split_edge['train']['edge'] = torch.tensor(train_edges.values)

    if args.mode == 'semi':
        valid_edges = all_edges_df[
            (all_edges_df[0].isin(pos_val_nodes) & all_edges_df[1].isin(pos_train_nodes)) |
            (all_edges_df[1].isin(pos_val_nodes) & all_edges_df[0].isin(pos_train_nodes))
        ]
        test_edges = all_edges_df[
            (all_edges_df[0].isin(pos_test_nodes) & all_edges_df[1].isin(pos_train_nodes)) |
            (all_edges_df[1].isin(pos_test_nodes) & all_edges_df[0].isin(pos_train_nodes))
        ]
    else:
        valid_edges = all_edges_df[
            all_edges_df[0].isin(pos_val_nodes) & all_edges_df[1].isin(pos_val_nodes)
        ]
        test_edges = all_edges_df[
            all_edges_df[0].isin(pos_test_nodes) & all_edges_df[1].isin(pos_test_nodes)
        ]

    valid_eval_edges, valid_test_edges = train_test_split(valid_edges.to_numpy(), test_size=0.5, random_state=42)
    test_eval_edges, test_test_edges = train_test_split(test_edges.to_numpy(), test_size=0.5, random_state=42)

    split_edge['valid']['edge_eval'] = torch.tensor(valid_eval_edges)
    split_edge['valid']['edge_test'] = torch.tensor(valid_test_edges)
    split_edge['test']['edge_eval'] = torch.tensor(test_eval_edges)
    split_edge['test']['edge_test'] = torch.tensor(test_test_edges)

    valid_neg_edges = split_edge['valid']['edge_neg']
    test_neg_edges = split_edge['test']['edge_neg']

    valid_nodes_set = set(pos_val_nodes).union(set(pos_train_nodes))
    test_nodes_set = set(pos_test_nodes).union(set(pos_train_nodes))

    mask = [(u in valid_nodes_set and v in valid_nodes_set) for u, v in valid_neg_edges.numpy()]
    valid_neg_edges_filtered = valid_neg_edges[mask]

    mask = [(u in test_nodes_set and v in test_nodes_set) for u, v in test_neg_edges.numpy()]
    test_neg_edges_filtered = test_neg_edges[mask]

    valid_neg_eval, valid_neg_test = train_test_split(valid_neg_edges_filtered.numpy(), test_size=0.5, random_state=42)
    test_neg_eval, test_neg_test = train_test_split(test_neg_edges_filtered.numpy(), test_size=0.5, random_state=42)

    split_edge['valid']['edge_neg_eval'] = torch.tensor(valid_neg_eval)
    split_edge['valid']['edge_neg_test'] = torch.tensor(valid_neg_test)
    split_edge['test']['edge_neg_eval'] = torch.tensor(test_neg_eval)
    split_edge['test']['edge_neg_test'] = torch.tensor(test_neg_test)

    print('Edges in train, validation, and test: ', len(train_edges), len(valid_edges), len(test_edges))
    print('Nodes in train, validation, and test: ', len(pos_train_nodes), len(pos_val_nodes), len(pos_test_nodes))

    # Set up eval_train split
    torch.manual_seed(12345)
    idx = torch.randperm(split_edge['train']['edge'].size(0))
    idx = idx[:split_edge['valid']['edge_eval'].size(0)]
    split_edge['eval_train'] = {'edge': split_edge['train']['edge'][idx]}

    # Compute edge features
    np.random.seed(0)
    nx_graph = to_networkx(data, to_undirected=True)
    node_mask = []
    for _ in range(args.num_samples):
        node_mask.append(np.random.choice(500, size=200, replace=False))
    node_mask = np.array(node_mask)
    node_subset = np.random.choice(nx_graph.number_of_nodes(), size=500, replace=False)
    spd = get_spd_matrix(G=nx_graph, S=node_subset, max_spd=5)
    spd = torch.Tensor(spd).to(device)

    #edge_index = to_undirected(split_edge['train']['edge'].t().contiguous()).to(device)
    #edge_attr = spd[edge_index, :].mean(0)[:, node_mask].mean(2)
    #a_max = torch.max(edge_attr, dim=0, keepdim=True)[0]
    #a_min = torch.min(edge_attr, dim=0, keepdim=True)[0]
    #edge_attr = (edge_attr - a_min) / (a_max - a_min + 1e-6)

    connection_stats = check_cross_split_connections(split_edge, pos_train_nodes, pos_val_nodes, pos_test_nodes)

    model = GraphSAGE(x.size(-1), args.hidden_channels, args.hidden_channels,
                     args.num_layers, args.dropout).to(device)
    emb_ea = torch.nn.Embedding(args.num_samples, x.size(-1)).to(device)
    predictor = LinkPredictor(args.hidden_channels, args.hidden_channels, 1,
                            args.num_layers+1, args.dropout).to(device)
    model_str = "SAGE-EDGE"
    evaluator = Evaluator(name='ogbl-ddi')

    train_edge_index = to_undirected(split_edge['train']['edge'].t().contiguous()).to(device)
    edge_attr = spd[train_edge_index, :].mean(0)[:, node_mask].mean(2)
    a_max = torch.max(edge_attr, dim=0, keepdim=True)[0]
    a_min = torch.min(edge_attr, dim=0, keepdim=True)[0]
    edge_attr = (edge_attr - a_min) / (a_max - a_min + 1e-6)
    
    val_test_edge_index = torch.cat([
        to_undirected(split_edge['valid']['edge_eval'].t().contiguous()),
        to_undirected(split_edge['test']['edge_eval'].t().contiguous()),
        to_undirected(split_edge['train']['edge'].t().contiguous())
    ], dim=1).to(device)

    full_edge_attr = spd[val_test_edge_index, :].mean(0)[:, node_mask].mean(2)
    full_edge_attr = (full_edge_attr - a_min) / (a_max - a_min + 1e-6)

    for run in range(args.runs):
        random.seed(run)
        torch.manual_seed(run)
        if args.path == 'results/no_features':
            torch.nn.init.xavier_uniform_(emb.weight)
        torch.nn.init.xavier_uniform_(emb_ea.weight)
        model.reset_parameters()
        predictor.reset_parameters()
        optimizer = torch.optim.Adam(
            list(model.parameters()) + 
            ([] if args.path != 'results/no_features' else list(emb.parameters())) +
            list(emb_ea.parameters()) + list(predictor.parameters()), 
            lr=args.lr)
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=args.patience, min_lr=args.min_lr)

        run_time = []
        run_train_mems = 0
        run_test_mems = 0
        run_train_losses_temp = []
        run_valid_losses_temp = []
        run_test_hits = 0
        run_train_hits = 0
        list_of_test_hits = []
        list_of_train_hits = []
        num_epochs_completed = 0
        best_auc = 0.0
        best_average_precision = 0.0

        for epoch in range(1, 1 + args.epochs):
            start_time = time.time()
            loss, train_mem = train(model, predictor, edge_attr, x, emb_ea.weight, train_edge_index, 
                                  split_edge, optimizer, args.batch_size)
            run_train_mems = train_mem
            epoch_time = time.time() - start_time
            run_time.append(epoch_time)
            run_train_losses_temp.append(loss)
            torch.cuda.empty_cache()

            if epoch % args.eval_steps == 0:
                results, test_mem, valid_loss, auc, auprc = test(model, predictor, full_edge_attr, x, 
                                                               emb_ea.weight, val_test_edge_index, 
                                                               split_edge, evaluator, args.batch_size)
                run_test_mems = test_mem
                best_auc = max(best_auc, auc)
                best_average_precision = max(best_average_precision, auprc)
                scheduler.step(valid_loss)
                print(f'Current lr: {scheduler.get_last_lr()[0]:.6f}')

                if optimizer.param_groups[0]['lr'] <= args.min_lr:
                    print(f'Run {run + 1:02d}, Epoch {epoch:02d}: Learning rate below minimum ({args.min_lr}). Stopping.')
                    break

                if epoch % args.log_steps == 0:
                    for key, result in results.items():
                        train_hits, valid_hits, test_hits = result
                        print(key)
                        if key == 'Hits@20':
                            run_test_hits = max(test_hits, run_test_hits)
                            run_train_hits = max(train_hits, run_train_hits)
                        run_valid_losses_temp.append(valid_loss)
                        list_of_test_hits.append(test_hits)
                        list_of_train_hits.append(train_hits)

                        print(f'Run: {run + 1:02d}, '
                              f'Epoch: {epoch:02d}, '
                              f'Loss: {loss:.4f}, '
                              f'Train: {100 * train_hits:.2f}%, '
                              f'Valid: {100 * valid_hits:.2f}%, '
                              f'Test: {100 * test_hits:.2f}%')
                    print('---')
            num_epochs_completed += 1

        save_results(args, run, run_time, run_train_mems, run_test_mems, run_test_hits,
                    run_train_losses_temp, run_valid_losses_temp, num_epochs_completed,
                    run_train_hits, best_auc, list_of_test_hits, list_of_train_hits, best_average_precision)

    model.eval()
    with torch.no_grad():
        # Usa o edge_index completo (sem dados de teste 'test_test')
        final_edge_index = val_test_edge_index.to(device)
        embeddings = model(x.to(device), final_edge_index,full_edge_attr, emb_ea.weight).cpu()

    os.makedirs("embeddings", exist_ok=True)
    torch.save(embeddings, f'embeddings/{model_str}_{args.emb_file}_final_embeddings_{args.path.split("/")[-1]}.pt')
    print(f"Embeddings salvos em: embeddings/{model_str}_{args.emb_file}_final_embeddings_{args.path.split('/')[-1]}.pt")

    torch.save({
        'embeddings': embeddings,
        'train_ids': pos_train_nodes,
        'val_ids': pos_val_nodes,
        'test_ids': pos_test_nodes,
    }, f'embeddings/{model_str}_{args.emb_file}_final_embeddings_with_splits_{args.path.split("/")[-1]}.pt')


if __name__ == "__main__":
    main()