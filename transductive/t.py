import subprocess
import os
import itertools
from datetime import datetime

# --- Configurações dos Experimentos ---
# Defina aqui as combinações de modelos, embeddings e hiperparâmetros
# que você deseja testar.

# Caminho base para salvar os resultados de cada tipo de embedding
BASE_RESULTS_PATH = "results"

# Embeddings disponíveis e seus caminhos/descrições
# Adicione ou remova conforme os arquivos .pt que você gerou
EMBEDDING_CONFIGS = {
    "no_features": {
        "file": None,  # Special case for no embeddings
        "desc_path": "no_features"
    },
    "chemberta_smiles": {
        "file": "drug_smiles_embeddings_chemberta.pt",
        "desc_path": "with_smiles/chemberta" # Subdiretório para resultados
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

# Modelos GNN a serem testados e seus parâmetros específicos
# Ajuste hidden_channels e num_layers conforme as melhores configurações para cada GNN
# que você deseja comparar (ou teste múltiplas para cada um).
MODEL_CONFIGS = {
    "SAGE-EDGE": {
        "arg_flag": "", # Sem flag específica, será o padrão se outras flags não forem true
        "hidden_channels": [512], # Teste com 512 canais ocultos
        "num_layers": [2] # Teste com 2 camadas
    }
}

# Parâmetros comuns a todos os experimentos
COMMON_ARGS = {
    "device": 0, # Mude para a GPU que deseja usar (0, 1, etc.) ou -1 para CPU
    "dropout": 0.3,
    "batch_size": 64 * 1024,
    "lr": 0.001,
    "epochs": 200,
    "eval_steps": 1,
    "patience": 5,
    "min_lr": 1e-5,
    "runs": 3, # Número de execuções para cada combinação (para estatísticas)
}

def run_experiment(model_name, model_args, embedding_key, embedding_args, common_args):
    """
    Executa um único experimento chamando main.py com os argumentos apropriados.
    """
    print(f"\n--- Iniciando Experimento ---")
    print(f"Modelo: {model_name}, Embedding: {embedding_key}")
    print(f"Hiperparâmetros: Hidden={model_args['hidden_channels']}, Layers={model_args['num_layers']}")

    # Construir o comando base
    command = ["python", "sage-edge.py"]

    # Adicionar argumentos comuns
    for arg, value in common_args.items():
        command.append(f"--{arg}")
        command.append(str(value))
    
    # Adicionar caminho para salvar resultados específicos deste embedding
    results_path_for_embedding = os.path.join(BASE_RESULTS_PATH, embedding_args["desc_path"])
    os.makedirs(results_path_for_embedding, exist_ok=True) # Garante que a pasta existe
    command.append("--path")
    command.append(results_path_for_embedding)

    # Adicionar argumento do ficheiro de embedding (apenas se não for "no_features")
    if embedding_key != "no_features":
        command.append("--emb_file")
        command.append(embedding_args["file"])

    # Adicionar flag do modelo GNN
    if model_args["arg_flag"]: # Se não for GCN, que é o padrão
        command.append(model_args["arg_flag"])
    
    # Adicionar hiperparâmetros específicos do modelo
    command.append(f"--hidden_channels")
    command.append(str(model_args["hidden_channels"]))
    command.append(f"--num_layers")
    command.append(str(model_args["num_layers"]))

    print(f"Executando comando: {' '.join(command)}")

    try:
        # Usar subprocess.run para executar o script main.py
        # capture_output=False permite que a saída de main.py seja exibida no console
        result = subprocess.run(command, check=True)
        print(f"--- Experimento {model_name} com {embedding_key} concluído com sucesso! ---")
    except subprocess.CalledProcessError as e:
        print(f"--- ERRO no Experimento {model_name} com {embedding_key}: ---")
        print(f"Comando falhou com código de saída {e.returncode}")
    except Exception as e:
        print(f"--- ERRO inesperado ao executar {model_name} com {embedding_key}: {e} ---")

if __name__ == "__main__":
    print(f"Iniciando ciclo de experimentos em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Itera sobre todas as combinações de modelos e embeddings
    for embedding_key, embedding_args in EMBEDDING_CONFIGS.items():
        for model_name, model_base_args in MODEL_CONFIGS.items():
            # Para cada modelo, testar todas as combinações de hidden_channels e num_layers
            # (Se você tiver múltiplos valores para eles)
            for hidden_channels in model_base_args["hidden_channels"]:
                for num_layers in model_base_args["num_layers"]:
                    current_model_args = {
                        "arg_flag": model_base_args["arg_flag"],
                        "hidden_channels": hidden_channels,
                        "num_layers": num_layers
                    }
                    run_experiment(model_name, current_model_args, embedding_key, embedding_args, COMMON_ARGS)
    
    print(f"\nTodos os experimentos concluídos em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Verifique a pasta 'results/' para os ficheiros JSON com os resultados.")