import random
import argparse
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
from sklearn.metrics import roc_auc_score, average_precision_score

from logger import Logger

from ogb.linkproppred import PygLinkPropPredDataset, Evaluator

import time

import json
import os
from pathlib import Path

def save_results(args, run, total_time, train_mems, test_mems, test_hits, train_losses, valid_losses,num_epochs_completed, train_hits, best_auc, list_of_test_hits, list_of_train_hits):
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
        'test_memory': test_mems,
        'hits20': test_hits,
        'train_losses': train_losses,
        'valid_losses': valid_losses,
        'num_epochs_completed': num_epochs_completed,
        'train_hits': train_hits,
        'best_auc': best_auc,
        'list_of_test_hits': list_of_test_hits,
        'list_of_train_hits': list_of_train_hits,
    }
    
    Path("results").mkdir(exist_ok=True)
    filename = f"{args.path}/gnn_feat_{results['model_type']}_h{args.hidden_channels}_l{args.num_layers}_run{run}.json"
    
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


def train(model, predictor, edge_attr, x, emb_ea, adj_t, split_edge, optimizer, batch_size):
    edge_index = adj_t

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(x.device)

    model.train()
    predictor.train()

    pos_train_edge = split_edge['train']['edge'].to(x.device)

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
        loss.backward(retain_graph=True)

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

    auc = roc_auc_score(valid_labels.cpu(), valid_preds.cpu())
    print(f'Test ROC-AUC: {auc:.4f}')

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


def main():
    parser = argparse.ArgumentParser(description='Link_Pred_DDI')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--num_layers', type=int, default=2)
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
    parser.add_argument('--emb_file', type=str, default='drug_smiles_embeddings_chemberta.pt',
                       help='Path to the drug SMILES embeddings file')
    parser.add_argument('--path', type=str, default='results/with_smiles/chemberta',
                       help='Path to save the results')
    args = parser.parse_args()
    print(args)

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    print(f'Using device: {device}')

    dataset = PygLinkPropPredDataset(name='ogbl-ddi')
    data = dataset[0]
    edge_index = data.edge_index.to(device)

    if args.path != 'results/no_features':
        embedding = torch.load(args.emb_file, map_location='cpu').to(device)
        project = torch.nn.Linear(embedding.size(-1), args.hidden_channels).to(device)
        x = project(embedding)
    else:
        emb = torch.nn.Embedding(data.num_nodes, args.hidden_channels).to(device)
        torch.nn.init.xavier_uniform_(emb.weight)
        x = emb.weight

    split_edge = dataset.get_edge_split()

    # We randomly pick some training samples that we want to evaluate on:
    torch.manual_seed(12345)
    idx = torch.randperm(split_edge['train']['edge'].size(0))
    idx = idx[:split_edge['valid']['edge'].size(0)]
    split_edge['eval_train'] = {'edge': split_edge['train']['edge'][idx]}

    model = GraphSAGE(x.size(-1), args.hidden_channels, args.hidden_channels,
                      args.num_layers, args.dropout).to(device)

    emb_ea = torch.nn.Embedding(args.num_samples, x.size(-1)).to(device)
    predictor = LinkPredictor(args.hidden_channels, args.hidden_channels, 1,
                              args.num_layers+1, args.dropout).to(device)

    print('Number of parameters:',
          sum(p.numel() for p in list(model.parameters()) +
          list(predictor.parameters()) + list(emb_ea.parameters())))

    # encode distance information
    np.random.seed(0)
    nx_graph = to_networkx(data, to_undirected=True)
    node_mask = []
    for _ in range(args.num_samples):
        node_mask.append(np.random.choice(500, size=200, replace=False))
    node_mask = np.array(node_mask)
    node_subset = np.random.choice(nx_graph.number_of_nodes(), size=500, replace=False)
    spd = get_spd_matrix(G=nx_graph, S=node_subset, max_spd=5)
    spd = torch.Tensor(spd).to(device)

    edge_attr = spd[edge_index, :].mean(0)[:, node_mask].mean(2)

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
        if args.path == 'results/no_features':
            torch.nn.init.xavier_uniform_(emb.weight)
        torch.nn.init.xavier_uniform_(emb_ea.weight)
        model.reset_parameters()
        predictor.reset_parameters()
        optimizer = torch.optim.Adam(
            list(model.parameters()) + 
             ([] if args.path != 'results/no_features' else list(emb.parameters())) +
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
        run_valid_losses_temp = []
        run_test_hits = 0
        run_train_hits = 0
        list_of_test_hits = []
        list_of_train_hits = []
        num_epochs_completed = 0
        best_auc = 0.0
        
        best_val_loss = float('inf')
        patience = args.patience
        bad_epochs = 0
        min_lr = args.min_lr
        num_epochs_completed = 0

        for epoch in range(1, 1 + args.epochs):
            start_time = time.time()

            loss, train_mem = train(model, predictor, edge_attr, x, emb_ea.weight, edge_index, split_edge,
                         optimizer, args.batch_size)

            run_train_mems = train_mem # Memória máxima alocada na GPU durante o treino

            epoch_time = time.time() - start_time
            run_time.append(epoch_time) # Tempo de execução do epoch

            run_train_losses_temp.append(loss) # Perda média do epoch
            
            torch.cuda.empty_cache()

            if epoch % args.eval_steps == 0:
                results, test_mem, valid_loss, auc = test(model, predictor, edge_attr, x, emb_ea.weight, edge_index, split_edge,
                               evaluator, args.batch_size)

                run_test_mems = test_mem # Memória máxima alocada na GPU durante o teste
                
                best_auc = max(best_auc, auc)

                scheduler.step(valid_loss)
                print(f'Atual lr: {scheduler.get_last_lr()[0]:.6f}')

                if optimizer.param_groups[0]['lr'] < args.min_lr:
                    print(f'Run {run + 1:02d}, Epoch {epoch:02d}: '
                          f'Learning rate is below minimum ({args.min_lr}). Stopping training.')
                    break

                for key, result in results.items():
                    loggers[key].add_result(run, result)

                if epoch % args.log_steps == 0:
                    for key, result in results.items():
                        train_hits, valid_hits, test_hits = result
                        if key == 'Hits@20':
                            run_test_hits = max(test_hits, run_test_hits)
                            run_train_hits = max(train_hits, run_train_hits)
                        
                        run_valid_losses_temp.append(valid_loss)

                        list_of_test_hits.append(test_hits)
                        list_of_train_hits.append(train_hits)

                        print(key)
                        print(f'Run: {run + 1:02d}, '
                              f'Epoch: {epoch:02d}, '
                              f'Loss: {loss:.4f}, '
                              f'Train: {100 * train_hits:.2f}%, '
                              f'Valid: {100 * valid_hits:.2f}%, '
                              f'Test: {100 * test_hits:.2f}%')
                    print('---')

        save_results(args, run, run_time, run_train_mems, run_test_mems, run_test_hits ,
                     run_train_losses_temp, run_valid_losses_temp, num_epochs_completed, run_train_hits, best_auc, list_of_test_hits, list_of_train_hits)

        for key in loggers.keys():
            print(key)
            loggers[key].print_statistics(run)

    for key in loggers.keys():
        print(key)
        loggers[key].print_statistics()


if __name__ == "__main__":
    main()