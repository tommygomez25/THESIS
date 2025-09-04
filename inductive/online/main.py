import argparse
import pickle
import numpy as np
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.utils import negative_sampling
from torch_geometric.nn import GATConv
from torch_geometric.nn import LSTMAggregation

import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv, SAGEConv

from ogb.linkproppred import PygLinkPropPredDataset, Evaluator

import time

from eval import compute_auc
from sklearn.metrics import f1_score

import json
import os
from pathlib import Path
from utils import print_and_log

def save_results(args, run, total_time, train_mems, train_losses, train_online_losses,num_epochs_completed):
    results = {
        'model_type': 'GAT' if args.use_gat else 'SAGE' if args.use_sage else 'GCN',
        'run' : run,
        'hidden_channels': args.hidden_channels,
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


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout):
        super(GCN, self).__init__()

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels, cached=True))
        for _ in range(num_layers - 2):
            self.convs.append(
                GCNConv(hidden_channels, hidden_channels, cached=True))
        self.convs.append(GCNConv(hidden_channels, out_channels, cached=True))

        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, adj_t):
        for conv in self.convs[:-1]:
            x = conv(x, adj_t)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)
        return x


class SAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout, aggregator='mean'):
        super(SAGE, self).__init__()

        self.convs = torch.nn.ModuleList()
        self.dropout = dropout
        self.aggregator = aggregator

        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggregator))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels,
                                       aggr=aggregator))
        self.convs.append(SAGEConv(hidden_channels, out_channels,
                                   aggr=aggregator))

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, adj_t):
        for conv in self.convs[:-1]:
            x = conv(x, adj_t)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)

        return x


class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout, heads=2):
        super(GAT, self).__init__()

        self.heads = heads
        self.convs = torch.nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels // heads, heads=heads,
                                  dropout=dropout))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels // heads,
                                      heads=heads, dropout=dropout))
        self.convs.append(GATConv(hidden_channels, out_channels,
                                  heads=1, concat=False, dropout=dropout))
        self.dropout = dropout
    
    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
    
    def forward(self, x, adj_t):
        row, col = adj_t # ligeira mudança comparativamente ao gnn.py transdutivo
        edge_index = torch.stack([col, row], dim=0)
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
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
        x = x_i * x_j # element-wise product in the last layer to get the pair-wise node embeddings
        for lin in self.lins[:-1]:
            x = lin(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return torch.sigmoid(x)


def train(model, predictor, emb, edge_index, pos_train_edge, batch_size, optimizer, device):

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device) # Reseta as estatísticas de memória da GPU

    model.train() # Modo treino
    predictor.train() # Modo treino

    total_loss = total_examples = 0 # Perda total e número total de amostras
    for edge_id in DataLoader(range(pos_train_edge.shape[0]), batch_size, shuffle=True):
        optimizer.zero_grad()
        h = model(emb, edge_index) # Passa os nós pelo modelo para obter as representações

        pos_edge = pos_train_edge[edge_id].T # Lote de arestas positivas de treino
        pos_pred = predictor(h[pos_edge[0]], h[pos_edge[1]]) # Faz a predição para as arestas positivas
        pos_loss = -torch.log(pos_pred + 1e-15).mean() # Perda logarítmica negativa para as arestas positivas

        # Gera amostras negativas (arestas inexistentes no grafo)
        neg_edge = negative_sampling(edge_index, num_nodes=emb.shape[0],
                                        num_neg_samples=edge_id.shape[0], method='dense') # Gera amostras negativas
        neg_pred = predictor(h[neg_edge[0]], h[neg_edge[1]]) # Faz a predição para as arestas negativas
        neg_loss = -torch.log(1 - neg_pred + 1e-15).mean() # Perda logarítmica negativa para as arestas negativas

        loss = pos_loss + neg_loss # Soma as perdas positiva e negativa
        loss.backward() # Calcula os gradientes

        #torch.nn.utils.clip_grad_norm_([emb], 1.0)
        #torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        #torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)

        optimizer.step() # Atualiza os parâmetros do modelo
        num_examples = pos_pred.size(0) # Número de exemplos no lote
        total_loss += loss.item() * num_examples # Acumula a perda ponderada pelo número de exemplos
        total_examples += num_examples # Atualiza o número total de exemplos
    mem = torch.cuda.max_memory_allocated(emb.device) if torch.cuda.is_available() else 0 # Memória máxima alocada na GPU
    return total_loss / total_examples, mem # Retorna a perda média por amostra

    

def online_train(model, predictor, emb, edge_index, pos_train_edge, neg_train_edges,
                 batch_size, optimizer, device):
    model.train()
    predictor.train()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device) # Reseta as estatísticas de memória da GPU
    
    total_loss = total_examples = 0 # Perda total e número total de amostras

    for edge_id in DataLoader(range(pos_train_edge.shape[0]), batch_size, shuffle=True):
        optimizer.zero_grad()

        h = model(emb, edge_index) # Passa os nós pelo modelo para obter as representações

        pos_edge = pos_train_edge[edge_id].T # Lote de arestas positivas de treino
        pos_pred = predictor(h[pos_edge[0]], h[pos_edge[1]]) # Faz a predição para as arestas positivas
        pos_loss = -torch.log(pos_pred + 1e-15).mean() # Perda logarítmica negativa para as arestas positivas

        neg_idx = np.random.choice(len(neg_train_edges), edge_id.shape[0], replace=False) # Amostra negativa
        neg_edge = neg_train_edges[torch.from_numpy(neg_idx).to(device)] # Arestas negativas amostradas
        
        neg_edge = neg_edge.T
        neg_pred = predictor(h[neg_edge[0]], h[neg_edge[1]]) # Faz a predição para as arestas negativas
        neg_loss = -torch.log(1 - neg_pred + 1e-15).mean() # Perda logarítmica negativa para as arestas negativas

        loss = pos_loss + neg_loss # Soma as perdas positiva e negativa
        loss.backward() # Calcula os gradientes

        #torch.nn.utils.clip_grad_norm_([emb], 1.0) # Clipping dos gradientes
        #torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        #torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)

        optimizer.step() # Atualiza os parâmetros do modelo

        num_examples = pos_pred.size(0) # Número de exemplos no lote
        total_loss += loss.item() * num_examples # Acumula a perda ponderada pelo número de exemplos
        total_examples += num_examples # Atualiza o número total de exemplos

    mem = torch.cuda.max_memory_allocated(emb.device) if torch.cuda.is_available() else 0 # Memória máxima alocada na GPU
    return total_loss / total_examples, mem # Retorna a perda média por amostra
    


# Basicamente, ele verifica se uma aresta positiva está entre as K arestas mais prováveis que o modelo previu.
@torch.no_grad()
def test(model, predictor, x, adj_t, split_edge, evaluator, batch_size):

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(x.device)

    model.eval() # Coloca o modelo em modo de avaliação
    predictor.eval()

    h = model(x, adj_t)  # Obtém as representações dos nós passando-os pelo modelo

    # Obtém as arestas positivas e negativas de cada conjunto (treino, validação e teste)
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

     # Avalia as arestas positivas do conjunto de validação
    pos_valid_preds = []
    for perm in DataLoader(range(pos_valid_edge.size(0)), batch_size):
        edge = pos_valid_edge[perm].t()
        pos_valid_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    pos_valid_pred = torch.cat(pos_valid_preds, dim=0)

    # Avalia as arestas negativas do conjunto de validação
    neg_valid_preds = []
    for perm in DataLoader(range(neg_valid_edge.size(0)), batch_size):
        edge = neg_valid_edge[perm].t()
        neg_valid_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    neg_valid_pred = torch.cat(neg_valid_preds, dim=0)

    # Avalia as arestas positivas do conjunto de teste
    pos_test_preds = []
    for perm in DataLoader(range(pos_test_edge.size(0)), batch_size):
        edge = pos_test_edge[perm].t()
        pos_test_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    pos_test_pred = torch.cat(pos_test_preds, dim=0)

    # Avalia as arestas negativas do conjunto de teste
    neg_test_preds = []
    for perm in DataLoader(range(neg_test_edge.size(0)), batch_size):
        edge = neg_test_edge[perm].t()
        neg_test_preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
    neg_test_pred = torch.cat(neg_test_preds, dim=0)

    # Avalia o desempenho do modelo para diferentes valores de K no Hits@K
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

    mem = torch.cuda.max_memory_allocated(x.device) if torch.cuda.is_available() else 0 # Memória máxima alocada na GPU

    return results, mem


def online_test(model, predictor, emb, edge_index, pos_edges, neg_edges, batch_size):
    model.eval()
    predictor.eval()

    with torch.no_grad():
        pos_preds = []
        for edge_id in DataLoader(range(pos_edges.size(0)), batch_size, shuffle=False, drop_last=False):
            h = model(emb, edge_index) 
            edge = pos_edges[edge_id].t()
            pred = predictor(h[edge[0]], h[edge[1]])
            pred = pred.squeeze(-1)
            pos_preds += [pred.cpu()]
        pos_pred = torch.cat(pos_preds, dim=0)

        neg_preds_all_samples = []
        for edge_id in DataLoader(range(neg_edges.size(0)), batch_size, shuffle=False, drop_last=False):
            h = model(emb, edge_index)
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
    evaluator_ddi_style.K = 5
    hits_at_5 = evaluator_ddi_style.eval({
        'y_pred_pos': pos_pred,
        'y_pred_neg': neg_pred_all_samples,
    })['hits@5']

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
        'hits_at_5': hits_at_5,
        'auc': auc,
        'f1_score': f1,
    }

    # gerar 500 negatives para cada aresta positiva, ver iswso caom calama

    return metrics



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
    

def main():
    parser = argparse.ArgumentParser(description='OGBL-DDI (GNN)')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--log_steps', type=int, default=1)
    parser.add_argument('--use_sage', action='store_true')
    parser.add_argument('--use_sage_lstm', action='store_true')
    parser.add_argument('--use_sage_max', action='store_true')
    parser.add_argument('--use_gat', action='store_true')
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--hidden_channels', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=64 * 1024)
    parser.add_argument('--online_batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--online_lr', type=float, default=0.001)
    parser.add_argument('--optim_wd', type=float, default=0.0)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--eval_steps', type=int, default=1)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--online_steps', type=int, default=10, 
                        help='Number of gradient steps for online learning.')
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--data_path', type=str,
                    default='./dataset/online_init_3841-online_nodes_160-split_0.4_0.4_0.1_0.1-seed_0.pkl',
                    help='Path to data .pkl file')
    parser.add_argument('--node_dim', type=int, default=256,
                        help='Embedding dimension for nodes')
    parser.add_argument('--emb_file', type=str, default='drug_smiles_embeddings_chemberta.pt',
                       help='Path to the drug SMILES embeddings file')
    parser.add_argument('--path', type=str, default='results/with_smiles',
                       help='Path to save the results')
    args = parser.parse_args()
    print(args)

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    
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

    if args.path != 'results/no_features':
        embedding = torch.load(args.emb_file, map_location='cpu')
        x = embedding.to(device)
    else:
        emb = torch.nn.Embedding(len(init_nodes) + max(online_node_edge_index) + 1, args.hidden_channels).to(device)
        torch.nn.init.xavier_uniform_(emb.weight)
        x = emb.weight

    if args.use_sage:
        model = SAGE(x.size(-1), args.hidden_channels,
                     args.hidden_channels, args.num_layers,
                     args.dropout).to(device)
        model_str = 'SAGE'
    elif args.use_sage_lstm:
        model = SAGE(x.size(-1), args.hidden_channels,
                     args.hidden_channels, args.num_layers,
                     args.dropout, aggregator='lstm').to(device)
        model_str = 'SAGE-LSTM'
    elif args.use_gat:
        model = GAT(x.size(-1), args.hidden_channels,
                    args.hidden_channels, args.num_layers,
                    args.dropout).to(device)
        model_str = 'GAT'
    elif args.use_sage_max:
        model = SAGE(x.size(-1), args.hidden_channels,
                     args.hidden_channels, args.num_layers,
                     args.dropout, aggregator='max').to(device)
        model_str = 'SAGE-MAX'
    else:
        model = GCN(x.size(-1), args.hidden_channels,
                    args.hidden_channels, args.num_layers,
                    args.dropout).to(device)
        model_str = 'GCN'
    logfile.write(f"Model: {model_str}\n")
    
    predictor = LinkPredictor(args.hidden_channels, args.hidden_channels, 1,
                              args.num_layers, args.dropout).to(device)


    for run in range(args.runs):
        
        model.reset_parameters()
        predictor.reset_parameters()

        if args.path == 'results/no_features':
            torch.nn.init.xavier_uniform_(emb.weight)

        optimizer = torch.optim.Adam(
            list(model.parameters()) + 
            ([] if args.path != 'results/no_features' else list(emb.parameters())) +
            list(predictor.parameters()), lr=args.lr)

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

            loss, train_mem = train(model, predictor, x[:len(init_nodes)],
                                   init_edge_index, init_pos_train.T,
                                   args.batch_size, optimizer, device)

            print_and_log(logfile, f"Epoch {epoch}/{args.epochs}, Loss: {loss:.4f}")

            run_train_mems = train_mem # Memória máxima alocada na GPU durante o treino

            epoch_time = time.time() - start_time
            run_time.append(epoch_time) # Tempo de execução do epoch

            run_train_losses_temp.append(loss) # Perda média do epoch
            
            torch.cuda.empty_cache()
        
        # Online learning (optimize only the predictor and embedding, not the model)
        optimizer = torch.optim.Adam(
            list(predictor.parameters()) + 
            ([] if args.path != 'results/no_features' else list(emb.parameters())) ,
            lr=args.online_lr, weight_decay=args.optim_wd
        )

        curr_edge_index = init_edge_index
        curr_nodes = init_nodes

        
        node_metrics = {
            'mrr': [],
            'hits_at_5': [],
            'auc':[],
            'f1_score': [],
        }

        num_init_train_edges = init_pos_train.size(1)
        print_and_log(logfile, f"Initial training edges: {num_init_train_edges}")
        total_train_edges = num_init_train_edges

        for n_id, split in online_node_edge_index.items():
            train_msg, train_sup, train_neg = split['train_msg'], split['train_sup'], split['train_neg']
            valid, valid_neg = split['valid'], split['valid_neg']
            test, test_neg = split['test'], split['test_neg']

            num_msg_edges = train_msg.size(0)
            num_sup_edges = train_sup.size(0)
            total_train_edges += num_msg_edges + num_sup_edges

            # Move to device
            train_msg, train_sup, train_neg = [x.to(device) for x in [train_msg, train_sup, train_neg]]
            valid, valid_neg = [x.to(device) for x in [valid, valid_neg]]
            test, test_neg = [x.to(device) for x in [test, test_neg]]

            # Update graph with new node
            curr_edge_index = torch.cat((curr_edge_index, train_msg.T), dim=1)

            # Add new node to list of curr_nodes
            curr_nodes = torch.cat((curr_nodes, torch.as_tensor([n_id], device=device)))
            
            # Create new embedding for n_id with warm start
            with torch.no_grad():
                if args.path == 'results/no_features':
                    x[n_id] = x[curr_nodes].mean(dim=0)
            
            for step in range(args.online_steps):
                loss, train_mem = online_train(model, predictor, x[:n_id + 1],
                                             curr_edge_index, train_sup, train_neg,
                                             args.online_batch_size, optimizer, device)
                run_train_losses_online_temp.append(loss)
                

                print_and_log(logfile, f"Step {step + 1}/{args.online_steps}, Loss: {loss:.4f}")
            
            # save model checkpoint
            torch.save(model.state_dict(), os.path.join(model_dir, f"online_id:{n_id}_model.pt"))
            #torch.save(x[:n_id + 1].state_dict(), os.path.join(model_dir, f"online_id:{n_id}_emb.pt"))
            torch.save(predictor.state_dict(), os.path.join(model_dir, f"online_id:{n_id}_lp.pt"))

            # Test the model
            valid_metrics = online_test(
                model, predictor, x[:n_id + 1], curr_edge_index,
                valid, valid_neg, args.online_batch_size
            )

            
            test_metrics = online_test(
                model, predictor, x[:n_id + 1], curr_edge_index,
                test, test_neg, args.online_batch_size
            )
            
            for metric in node_metrics.keys():
                node_metrics[metric].append(test_metrics[metric])

            
            print_and_log(logfile, f"Node {n_id} Validation Metrics:")
            print_and_log(logfile, f"MRR: {valid_metrics['mrr']:.4f}, Hits@5: {valid_metrics['hits_at_5']:.4f}")
            print_and_log(logfile, f"AUC: {valid_metrics['auc']:.4f}")
            print_and_log(logfile, f"F1 Score: {valid_metrics['f1_score']:.4f}")

            print_and_log(logfile, f"\nNode {n_id} Test Metrics:")
            print_and_log(logfile, f"MRR: {test_metrics['mrr']:.4f}, Hits@5: {test_metrics['hits_at_5']:.4f}")
            print_and_log(logfile, f"AUC: {test_metrics['auc']:.4f}")
            print_and_log(logfile, f"F1 Score: {test_metrics['f1_score']:.4f}")
        
        print_and_log(logfile, f"\nFinal total training edges: {total_train_edges}")
        avg_metrics = {k: sum(v)/len(v) for k, v in node_metrics.items()}
        avg_metrics_filename = f"{args.path}/{model_str}_avg_metrics_run_{run}.json"
        with open(avg_metrics_filename, 'w') as f:
            json.dump(avg_metrics, f)
        print(f"Average metrics saved to {avg_metrics_filename}")


        save_results(args, run, run_time,run_train_mems,run_train_losses_temp, 
        run_train_losses_online_temp, num_epochs_completed)

if __name__ == "__main__":
    main()                         