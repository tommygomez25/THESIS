import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.utils import negative_sampling, sort_edge_index# Still imported, but not explicitly used in this mini-batch setup as LinkNeighborLoader handles negative sampling.
from torch_geometric.nn import GATConv
# from torch_geometric.nn import LSTMAggregation # Not used, removed
from sklearn.metrics import roc_auc_score # Still imported, but compute_auc is used from eval.py

import torch_geometric.transforms as T # Not used, removed
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.loader import LinkNeighborLoader # <-- Import this for mini-batching

from ogb.linkproppred import PygLinkPropPredDataset, Evaluator

from logger import Logger # Assuming 'logger.py' is available
from eval import compute_auc, eval_mrr # Assuming 'eval.py' is available. eval_mrr is not used, but kept for context if you need it.

import time

import json
import os
from pathlib import Path

def save_results(args, run, total_time, train_mems, test_mems, test_hits, train_losses, valid_losses, num_epochs_completed, train_hits, best_auc, list_of_test_hits, list_of_train_hits):
    """Saves the results of the training and evaluation."""
    model_type = 'SAGE'
    aggregator_type = args.aggregator

    results = {
        'model_type': model_type,
        'aggregator': aggregator_type, 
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
        'num_neighbors': args.num_neighbors,
        'list_of_test_hits': list_of_test_hits,
        'list_of_train_hits': list_of_train_hits,
    }

    Path(args.path).mkdir(parents=True, exist_ok=True) 

    # Nome do arquivo JSON dentro do diretório específico da run
    filename = os.path.join(args.path, f"run{run}.json") 
    # O nome do arquivo já é suficientemente distinto pois a pasta contém os hiperparâmetros.

    with open(filename, 'w') as f:
        json.dump(results, f)
    print(f"\nResults saved to {filename}!")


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

    def forward(self, x, edge_index):

        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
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

    def forward(self, node_embedding_i, node_embedding_j):
        # node_embedding_i and node_embedding_j are node embeddings
        # Element-wise product (Hadamard product) is a common choice for link prediction
        x = node_embedding_i * node_embedding_j 
        for lin in self.lins[:-1]:
            x = lin(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return torch.sigmoid(x)


def train(model, predictor, node_features, train_data, optimizer, batch_size, num_neighbors, device):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    predictor.train()

    # Create LinkNeighborLoader for training
    # `edge_label_index` specifies the positive edges to sample around
    # `neg_sampling_ratio` generates an equal number of negative samples per positive sample
    train_loader = LinkNeighborLoader(
        data=train_data, # Pass the entire data object
        num_neighbors=num_neighbors, # e.g., [20, 10] for 2 layers
        neg_sampling_ratio=1.0, # One negative sample per positive sample
        batch_size=batch_size,
        shuffle=True,
        num_workers=4
    )

    total_loss = total_examples = 0

    for batch in train_loader:
        optimizer.zero_grad()

        # Move batch data to device
        batch = batch.to(device)

        batch.edge_index = sort_edge_index(batch.edge_index, num_nodes=batch.x.size(0), sort_by_row=False) # Sort edges for better performance
        
        # h contains embeddings for nodes in the *current batch's subgraph*
        # batch.x are the node features, batch.edge_index are the edges in the sampled subgraph
        h = model(batch.x, batch.edge_index)

        # batch.edge_label_index contains the (src, dst) node IDs for the links in this batch
        # These IDs are already mapped to the nodes in `batch.x`
        positive_predictions = predictor(h[batch.edge_label_index[0]], h[batch.edge_label_index[1]])

        # batch.edge_label contains the labels for the links in batch.edge_label_index
        # It's a tensor of shape (num_sampled_links,) with 1s for positive and 0s for negative
        loss = F.binary_cross_entropy(positive_predictions.squeeze(), batch.edge_label.float())
        
        loss.backward()

        # Apply gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(node_features, 1.0)

        
        optimizer.step()

        num_examples = batch.edge_label.size(0)
        total_loss += loss.item() * num_examples
        total_examples += num_examples

    mem = torch.cuda.max_memory_allocated(device) if torch.cuda.is_available() else 0
    return total_loss / total_examples, mem

@torch.no_grad()
def test(model, predictor, all_node_features, full_graph_edge_index, split_edge, evaluator, batch_size, device):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model.eval()
    predictor.eval()

    node_embeddings = model(all_node_features, full_graph_edge_index)

    # Obtain positive and negative edges from each split (train, validation, and test)
    # Move these to the device where embeddings are.
    pos_train_edges = split_edge['eval_train']['edge'].to(device)
    pos_valid_edges = split_edge['valid']['edge'].to(device)
    neg_valid_edges = split_edge['valid']['edge_neg'].to(device)
    pos_test_edges = split_edge['test']['edge'].to(device)
    neg_test_edges = split_edge['test']['edge_neg'].to(device)

    # Helper function to get predictions in batches
    def get_predictions(edge_list, embeddings_tensor, pred_batch_size):
        preds = []
        # DataLoader for ranges is used for efficient batching of edges
        for perm in DataLoader(range(edge_list.size(0)), pred_batch_size):
            # Transpose to get (2, num_edges)
            current_batch_edges = edge_list[perm].t() 
            # Use embeddings directly for source and destination nodes
            preds += [predictor(embeddings_tensor[current_batch_edges[0]], 
                                embeddings_tensor[current_batch_edges[1]]).squeeze().cpu()]
        return torch.cat(preds, dim=0)

    # Evaluate positive edges from the training set
    pos_train_preds = get_predictions(pos_train_edges, node_embeddings, batch_size)

    # Evaluate positive edges from the validation set
    pos_valid_preds = get_predictions(pos_valid_edges, node_embeddings, batch_size)

    # Evaluate negative edges from the validation set
    neg_valid_preds = get_predictions(neg_valid_edges, node_embeddings, batch_size)

    # Evaluate positive edges from the test set
    pos_test_preds = get_predictions(pos_test_edges, node_embeddings, batch_size)

    # Evaluate negative edges from the test set
    neg_test_preds = get_predictions(neg_test_edges, node_embeddings, batch_size)
    
    # Validation Loss
    valid_preds_combined = torch.cat([pos_valid_preds, neg_valid_preds], dim=0)
    valid_labels_combined = torch.cat([torch.ones_like(pos_valid_preds), torch.zeros_like(neg_valid_preds)], dim=0)
    valid_loss = F.binary_cross_entropy(valid_preds_combined, valid_labels_combined)
    print(f'Validation Loss: {valid_loss:.4f}')
    
    # AUC
    auc = compute_auc(pos_test_preds, neg_test_preds)
    print(f'Test AUC: {auc:.4f}')

    # Evaluate Hits@K
    results = {}
    for K in [10, 20, 30]:
        evaluator.K = K
        # OGB evaluates train hits against valid negatives
        train_hits = evaluator.eval({
            'y_pred_pos': pos_train_preds,
            'y_pred_neg': neg_valid_preds, 
        })[f'hits@{K}']
        valid_hits = evaluator.eval({
            'y_pred_pos': pos_valid_preds,
            'y_pred_neg': neg_valid_preds,
        })[f'hits@{K}']
        test_hits = evaluator.eval({
            'y_pred_pos': pos_test_preds,
            'y_pred_neg': neg_test_preds,
        })[f'hits@{K}']

        results[f'Hits@{K}'] = (train_hits, valid_hits, test_hits)

    mem = torch.cuda.max_memory_allocated(device) if torch.cuda.is_available() else 0
    return results, mem, valid_loss.item(), auc


def main():
    parser = argparse.ArgumentParser(description='OGBL-DDI (GNN)')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--log_steps', type=int, default=1)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--hidden_channels', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=64 * 1024)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--eval_steps', type=int, default=1)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--num_neighbors', type=int, nargs='+', default=[200,100], 
                        help='Number of neighbors to sample for each layer (list of ints)')
    parser.add_argument('--aggregator', type=str, default='mean',
                    choices=['mean', 'lstm', 'max'], # 'gcn_aggr' seria se SAGEConv suportasse.
                    help='Aggregator type for SAGEConv (mean, lstm, max). '
                        )
    parser.add_argument('--emb_file', type=str, default='drug_smiles_embeddings_chemberta.pt',
                        help='Path to the drug SMILES embeddings file')
    parser.add_argument('--path', type=str, default='results/ablation',
                        help='Path to the results directory')
    args = parser.parse_args()
    print(args)

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    print(f'Using device: {device}')

    # Load dataset
    dataset = PygLinkPropPredDataset(name='ogbl-ddi')
    data = dataset[0]

    temp_edge_index = data.edge_index
    temp_edge_index = sort_edge_index(temp_edge_index, sort_by_row=False).to(device)

    split_edge = dataset.get_edge_split()

    # Initialize node features (embeddings) for ogbl-ddi.
    # The dataset does NOT come with node features, so we create learnable embeddings.
    # The input dimension for the GNN models will be args.hidden_channels.
    num_nodes = data.num_nodes
    node_embedding_layer = torch.load(args.emb_file, map_location='cpu')
    
    # Store the training adjacency matrix for LinkNeighborLoader and full graph inference in test.
    # `data.edge_index` will represent the full training graph for embedding generation.
    data.edge_index = split_edge['train']['edge'].t().to(device)

    
    # Assign the learnable embeddings as node features for the 'data' object.
    # This `data.x` will be used by LinkNeighborLoader for initial features of sampled nodes.
    data.x = node_embedding_layer.to(device)

    data.edge_index = sort_edge_index(data.edge_index, sort_by_row=False)

    split_edge = dataset.get_edge_split()

    # We randomly pick some training samples that we want to evaluate on:
    torch.manual_seed(12345)
    idx = torch.randperm(split_edge['train']['edge'].size(0))
    idx = idx[:split_edge['valid']['edge'].size(0)]
    split_edge['eval_train'] = {'edge': split_edge['train']['edge'][idx]}

    print('Number of edges in train split:', split_edge['train']['edge'].size(0))
    print('Number of edges in valid split:', split_edge['valid']['edge'].size(0))
    print('Number of edges in test split:', split_edge['test']['edge'].size(0))
    print('Number of nodes in the graph:', num_nodes)
    print('Initial node feature dimension (from embedding layer):', args.hidden_channels)

    # Ensure num_neighbors has enough values for your num_layers
    if len(args.num_neighbors) < args.num_layers:
        print(f"Warning: --num_neighbors ({args.num_neighbors}) has fewer values than --num_layers ({args.num_layers}). Padding with last value.")
        args.num_neighbors = args.num_neighbors + [args.num_neighbors[-1]] * (args.num_layers - len(args.num_neighbors))


    model = SAGE(data.x.size(-1), args.hidden_channels,
                 args.hidden_channels, args.num_layers,
                 args.dropout, aggregator=args.aggregator).to(device)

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
        
        # Optimizer now includes model and predictor parameters
        optimizer = torch.optim.Adam(
            list(model.parameters()) + 
            list(predictor.parameters()), lr=args.lr)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=args.patience,
            min_lr=args.min_lr,
        )

        # how many parameters in the model (GNN + Embedding + Predictor)
        num_params_gnn = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        num_params_predictor = sum(p.numel() for p in predictor.parameters() if p.requires_grad)
        total_num_params = num_params_gnn  + num_params_predictor
        print(f'Run {run + 1:02d}, Number of parameters (GNN: {num_params_gnn},  Predictor: {num_params_predictor}): {total_num_params}')

        run_times = []
        run_train_mems = []
        run_test_mems = []
        run_train_losses_per_epoch = []
        run_valid_losses_per_epoch = []
        run_max_test_hits_at_20 = 0.0
        run_max_train_hits_at_20 = 0.0
        num_epochs_completed = 0
        best_auc = 0.0
        list_of_test_hits = []
        list_of_train_hits = []        

        for epoch in range(1, 1 + args.epochs):
            start_time = time.time()

            # Pass the data object (which now contains node features and edge_index for training)
            loss, train_mem = train(model, predictor, data.x, data, 
                                    optimizer, args.batch_size, args.num_neighbors, device)
            
            run_train_mems.append(train_mem) # Store memory for this epoch

            epoch_time = time.time() - start_time
            run_times.append(epoch_time)

            run_train_losses_per_epoch.append(loss)
            
            torch.cuda.empty_cache()

            if epoch % args.eval_steps == 0:
                # For testing, we use the full graph's node embeddings and edge index
                results, test_mem, valid_loss, auc = test(model, predictor, data.x, 
                                                          data.edge_index, split_edge, evaluator, 
                                                         args.batch_size, device)
                run_test_mems.append(test_mem) # Store memory for this evaluation

                best_auc = max(best_auc, auc)

                scheduler.step(valid_loss)
                print(f'Actual LR: {scheduler.get_last_lr()[0]:.6f}')

                if optimizer.param_groups[0]['lr'] <= args.min_lr:
                    print(f'Run {run + 1:02d}, Epoch {epoch:02d}: '
                          f'Learning rate is below minimum ({args.min_lr}). Stopping training.')
                    break

                for key, result in results.items():
                    loggers[key].add_result(run, result)

                if epoch % args.log_steps == 0:
                    for key, result in results.items():
                        train_hits, valid_hits, test_hits = result
                        if key == 'Hits@20':
                            run_max_test_hits_at_20 = max(test_hits, run_max_test_hits_at_20)
                            run_max_train_hits_at_20 = max(train_hits, run_max_train_hits_at_20)
                        run_valid_losses_per_epoch.append(valid_loss) # Store valid loss for this epoch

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
            num_epochs_completed += 1

        # Calculate average time per epoch for saving results
        avg_time_per_epoch = sum(run_times) / len(run_times) if run_times else 0
        save_results(args, run, avg_time_per_epoch, run_train_mems, run_test_mems, run_max_test_hits_at_20,
                     run_train_losses_per_epoch, run_valid_losses_per_epoch, num_epochs_completed, 
                     run_max_train_hits_at_20, best_auc, list_of_test_hits, list_of_train_hits)

        for key in loggers.keys():
            print(key)
            loggers[key].print_statistics(run)

    print("\n--- Final Statistics Across All Runs ---")
    for key in loggers.keys():
        print(key)
        loggers[key].print_statistics()


if __name__ == "__main__":
    main()