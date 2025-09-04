import subprocess
import os
from itertools import product

# Configuration settings
BASE_RESULTS_PATH = "results"

EMBEDDING_CONFIGS = {
    "no_features": {
        "file": None,  # Special case for no embeddings
        "desc_path": "no_features"
    },
    "chemberta_smiles": {
        "file": "drug_smiles_embeddings_chemberta.pt",
        "desc_path": "with_smiles/chemberta"
    },
    "bert_description": {
        "file": "drug_name_description_embeddings.pt",
        "desc_path": "with_description"
    },
    "rdkit_morgan_fps": {
        "file": "drug_smiles_morgan_fingerprints.pt",
        "desc_path": "with_smiles/rdkit"
    }
}

MODEL_CONFIGS = {
    "GCN": {
        "arg_flag": "",  # Default model
        "hidden_channels": [512],
        "num_layers": [2]
    },
    "SAGE": {
        "arg_flag": "--use_sage",
        "hidden_channels": [512],
        "num_layers": [1, 2]
    },
    "GAT": {
        "arg_flag": "--use_gat",
        "hidden_channels": [512],
        "num_layers": [2]
    },
    "SAGE_MAX": {
        "arg_flag": "--use_sage_max",
        "hidden_channels": [512],
        "num_layers": [2]
    }
}

COMMON_ARGS = {
    "device": 0,
    "dropout": 0.3,
    "batch_size": 64 * 1024,
    "lr": 0.001,
    "epochs": 200,
    "eval_steps": 1,
    "patience": 5,
    "min_lr": 1e-6,
    "runs": 3,
}

def run_experiments():
    # Create base results directory if it doesn't exist
    os.makedirs(BASE_RESULTS_PATH, exist_ok=True)
    
    # Iterate through all combinations of embeddings, models, and hyperparameters
    for emb_name, emb_config in EMBEDDING_CONFIGS.items():
        emb_path = os.path.join(BASE_RESULTS_PATH, emb_config["desc_path"])
        
        for model_name, model_config in MODEL_CONFIGS.items():
            for hidden_channels, num_layers in product(model_config["hidden_channels"], 
                                                     model_config["num_layers"]):
                # Construct the command
                cmd = [
                    "python", "main.py",  # Replace with your actual script name
                    f"--path={emb_path}",
                    f"--hidden_channels={hidden_channels}",
                    f"--num_layers={num_layers}",
                    f"--device={COMMON_ARGS['device']}",
                    f"--dropout={COMMON_ARGS['dropout']}",
                    f"--batch_size={COMMON_ARGS['batch_size']}",
                    f"--lr={COMMON_ARGS['lr']}",
                    f"--epochs={COMMON_ARGS['epochs']}",
                    f"--eval_steps={COMMON_ARGS['eval_steps']}",
                    f"--patience={COMMON_ARGS['patience']}",
                    f"--min_lr={COMMON_ARGS['min_lr']}",
                    f"--runs={COMMON_ARGS['runs']}",
                ]
                
                # Add embedding file if not the "no_features" case
                if emb_name != "no_features":
                    cmd.append(f"--emb_file={emb_config['file']}")
                
                # Add model-specific flag if it exists
                if model_config["arg_flag"]:
                    cmd.append(model_config["arg_flag"])
                
                print("\n" + "="*80)
                print(f"Running experiment with:")
                print(f"Embedding: {emb_name} ({'no features' if emb_name == 'no_features' else emb_config['file']})")
                print(f"Model: {model_name}")
                print(f"Hidden channels: {hidden_channels}")
                print(f"Num layers: {num_layers}")
                print("Command:", " ".join(cmd))
                print("="*80 + "\n")
                
                # Run the command
                subprocess.run(cmd, check=True)

if __name__ == "__main__":
    run_experiments()