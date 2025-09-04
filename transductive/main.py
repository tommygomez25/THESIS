import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.utils import negative_sampling
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from sklearn.metrics import roc_auc_score, average_precision_score
import torch_geometric.transforms as T
from ogb.linkproppred import PygLinkPropPredDataset, Evaluator
from logger import Logger
import time
import json
from pathlib import Path

def save_results(args, run, total_time, train_mems, test_mems, test_hits, train_losses, valid_losses, num_epochs_completed, train_hits, best_auc, list_of_test_hits, list_of_train_hits):
    """Saves the results of the training and evaluation."""
    results = {
        'model_type': 'GAT' if args.use_gat else
        'SAGE' if args.use_sage else \
        'SAGE_MAX' if args.use_sage_max else \
        'SAGE_LSTM' if args.use_sage_lstm else 'GCN',
        'run': run, 
        'hidden_channels': args.hidden_channels,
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

    Path(args.path).mkdir(parents=True, exist_ok=True)
    filename = f"{args.path}/gnn_feat_{results['model_type']}_h{args.hidden_channels}_l{args.num_layers}_d{args.dropout}_run{run}.json"
    
    with open(filename, 'w') as f:
        json.dump(results, f)
    print(f"\nResults saved to {filename}!")

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super(GCN, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels, cached=True))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels, cached=True))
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
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, aggregator='mean'):
        super(SAGE, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.dropout = dropout
        self.aggregator = aggregator
        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggregator))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggregator))
        self.convs.append(SAGEConv(hidden_channels, out_channels, aggr=aggregator))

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
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, heads=2):
        super(GAT, self).__init__()
        self.heads = heads
        self.convs = torch.nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels // heads, heads=heads, dropout=dropout))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels // heads, heads=heads, dropout=dropout))
        self.convs.append(GATConv(hidden_channels, out_channels, heads=1, concat=False, dropout=dropout))
        self.dropout = dropout
    
    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
    
    def forward(self, x, adj_t):
        row, col, _ = adj_t.coo()
        edge_index = torch.stack([col, row], dim=0)
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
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

def train(model, predictor, x, adj_t, split_edge, optimizer, batch_size):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(x.device)

    row, col, _ = adj_t.coo()
    edge_index = torch.stack([col, row], dim=0)

    model.train()
    predictor.train()

    pos_train_edge = split_edge['train']['edge'].to(x.device)
    print(pos_train_edge.shape)
    total_loss = total_examples = 0

    for perm in DataLoader(range(pos_train_edge.size(0)), batch_size, shuffle=True):
        optimizer.zero_grad()
        h = model(x, adj_t)
        edge = pos_train_edge[perm].t()
        pos_out = predictor(h[edge[0]], h[edge[1]])
        pos_loss = -torch.log(pos_out + 1e-15).mean()

        edge = negative_sampling(edge_index, num_nodes=x.size(0), num_neg_samples=perm.size(0), method='dense')
        neg_out = predictor(h[edge[0]], h[edge[1]])
        neg_loss = -torch.log(1 - neg_out + 1e-15).mean()

        pos_labels = torch.ones_like(pos_out)
        neg_labels = torch.zeros_like(neg_out)
        all_preds = torch.cat([pos_out, neg_out], dim=0)
        all_labels = torch.cat([pos_labels, neg_labels], dim=0)
        loss = F.binary_cross_entropy(all_preds, all_labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
        optimizer.step()

        num_examples = pos_out.size(0)
        total_loss += loss.item() * num_examples
        total_examples += num_examples

    mem = torch.cuda.max_memory_allocated(x.device) if torch.cuda.is_available() else 0
    return total_loss / total_examples, mem

@torch.no_grad()
def test(model, predictor, x, adj_t, split_edge, evaluator, batch_size):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(x.device)

    model.eval()
    predictor.eval()
    h = model(x, adj_t)

    pos_train_edge = split_edge['eval_train']['edge'].to(x.device)
    pos_valid_edge = split_edge['valid']['edge'].to(x.device)
    neg_valid_edge = split_edge['valid']['edge_neg'].to(x.device)
    pos_test_edge = split_edge['test']['edge'].to(x.device)
    neg_test_edge = split_edge['test']['edge_neg'].to(x.device)

    def evaluate_edges(edges):
        preds = []
        for perm in DataLoader(range(edges.size(0)), batch_size):
            edge = edges[perm].t()
            preds += [predictor(h[edge[0]], h[edge[1]]).squeeze().cpu()]
        return torch.cat(preds, dim=0)

    pos_train_pred = evaluate_edges(pos_train_edge)
    pos_valid_pred = evaluate_edges(pos_valid_edge)
    neg_valid_pred = evaluate_edges(neg_valid_edge)
    pos_test_pred = evaluate_edges(pos_test_edge)
    neg_test_pred = evaluate_edges(neg_test_edge)

    valid_preds = torch.cat([pos_valid_pred, neg_valid_pred], dim=0)
    valid_labels = torch.cat([torch.ones_like(pos_valid_pred), torch.zeros_like(neg_valid_pred)], dim=0)
    valid_loss = F.binary_cross_entropy(valid_preds, valid_labels)
    print(f'Validation Loss: {valid_loss:.4f}')

    auc = roc_auc_score(valid_labels.cpu(), valid_preds.cpu())
    print(f'Test ROC-AUC: {auc:.4f}')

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
    return results, mem, valid_loss.item(), auc

def main():
    parser = argparse.ArgumentParser(description='OGBL-DDI (GNN)')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--log_steps', type=int, default=1)
    parser.add_argument('--use_sage', action='store_true')
    parser.add_argument('--use_sage_max', action='store_true')
    parser.add_argument('--use_sage_lstm', action='store_true')
    parser.add_argument('--use_gat', action='store_true')
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--hidden_channels', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=64 * 1024)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=200)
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

    dataset = PygLinkPropPredDataset(name='ogbl-ddi', transform=T.ToSparseTensor())
    data = dataset[0]
    adj_t = data.adj_t.to(device)

    
    if args.path != 'results/no_features':
        embedding = torch.load(args.emb_file, map_location='cpu')
        x = embedding.to(device)
    else:
        emb = torch.nn.Embedding(data.num_nodes, args.hidden_channels).to(device)
        torch.nn.init.xavier_uniform_(emb.weight)
        x = emb.weight

    split_edge = dataset.get_edge_split()
    torch.manual_seed(12345)
    idx = torch.randperm(split_edge['train']['edge'].size(0))
    idx = idx[:split_edge['valid']['edge'].size(0)]
    split_edge['eval_train'] = {'edge': split_edge['train']['edge'][idx]}

    if args.use_sage:
        model = SAGE(x.size(-1), args.hidden_channels, args.hidden_channels,
                     args.num_layers, args.dropout).to(device)
    elif args.use_sage_max:
        model = SAGE(x.size(-1), args.hidden_channels, args.hidden_channels,
                     args.num_layers, args.dropout, aggregator='max').to(device)
    elif args.use_sage_lstm:
        model = SAGE(x.size(-1), args.hidden_channels, args.hidden_channels,
                     args.num_layers, args.dropout, aggregator='lstm').to(device)
    elif args.use_gat:
        model = GAT(x.size(-1), args.hidden_channels, args.hidden_channels,
                    args.num_layers, args.dropout).to(device)
    else:
        model = GCN(x.size(-1), args.hidden_channels, args.hidden_channels,
                    args.num_layers, args.dropout).to(device)

    predictor = LinkPredictor(args.hidden_channels, args.hidden_channels, 1,
                             args.num_layers, args.dropout).to(device)
    evaluator = Evaluator(name='ogbl-ddi')
    loggers = {
        'Hits@10': Logger(args.runs, args),
        'Hits@20': Logger(args.runs, args),
        'Hits@30': Logger(args.runs, args),
    }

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
            optimizer, mode='min', factor=0.5, patience=args.patience, min_lr=args.min_lr)

        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'Run {run + 1:02d}, Number of parameters: {num_params}')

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

        for epoch in range(1, 1 + args.epochs):
            start_time = time.time()
            loss, train_mem = train(model, predictor, x, adj_t, split_edge, optimizer, args.batch_size)
            run_train_mems = train_mem
            epoch_time = time.time() - start_time
            run_time.append(epoch_time)
            run_train_losses_temp.append(loss)
            torch.cuda.empty_cache()

            if epoch % args.eval_steps == 0:
                results, test_mem, valid_loss, auc = test(model, predictor, x, adj_t, split_edge, evaluator, args.batch_size)
                run_test_mems = test_mem
                best_auc = max(best_auc, auc)
                scheduler.step(valid_loss)
                print(f'Current lr: {scheduler.get_last_lr()[0]:.6f}')

                if optimizer.param_groups[0]['lr'] <= args.min_lr:
                    print(f'Run {run + 1:02d}, Epoch {epoch:02d}: Learning rate is below minimum ({args.min_lr}). Stopping training.')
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
                        print(f'Run: {run + 1:02d}, Epoch: {epoch:02d}, Loss: {loss:.4f}, '
                              f'Train: {100 * train_hits:.2f}%, Valid: {100 * valid_hits:.2f}%, Test: {100 * test_hits:.2f}%')
                    print('---')
            num_epochs_completed += 1

        save_results(args, run, run_time, run_train_mems, run_test_mems, run_test_hits,
                     run_train_losses_temp, run_valid_losses_temp, num_epochs_completed, 
                     run_train_hits, best_auc, list_of_test_hits, list_of_train_hits)

        for key in loggers.keys():
            print(key)
            loggers[key].print_statistics(run)

    for key in loggers.keys():
        print(key)
        loggers[key].print_statistics()

if __name__ == "__main__":
    main()