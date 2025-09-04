import subprocess
import os
import itertools
from datetime import datetime
from pathlib import Path

# --- Configurações dos Experimentos de Ablation ---

# Caminho base para salvar os resultados
BASE_RESULTS_PATH = "results/ablation"

# Tipos de agregadores para GraphSAGE (incluindo GCN como baseline)
# Mapeamento do nome lógico para as flags e argumentos no main.py
MODEL_CONFIGS = {
    "SAGE_Mean": {
        "flags": [ "--aggregator", "mean"],
        "base_name": "SAGE_Mean"
    },
    #"SAGE_Max": {
    #    "flags": [ "--aggregator", "max"],
    #    "base_name": "SAGE_Max"
    #}
}

# Hiperparâmetros a testar
# Você pode ter uma lista de valores para cada um para testar múltiplas combinações
HYPERPARAMETERS = {
    "hidden_channels": [64,128, 256],
    "num_layers": [1, 2, 3],
    "dropout": [0.3, 0.5],
    "lr": [0.001], 
    # num_neighbors deve ser uma lista de listas, onde a lista interna tem `num_layers` elementos
    # Vamos gerar isso dinamicamente para compatibilidade com num_layers
    "base_num_neighbors_options": [100,50,20] # Opções para cada camada
}

# Parâmetros comuns a todas as execuções
COMMON_ARGS = {
    "device": 0, 
    "batch_size": 64 * 1024,
    "epochs": 100,
    "eval_steps": 1,
    "patience": 5,
    "min_lr": 1e-5,
    "runs": 3, # Número de execuções para cada combinação (para estatísticas)
}

def generate_num_neighbors_configs(num_layers, base_options):
    """
    Gera configurações estritamente decrescentes de num_neighbors compatíveis com num_layers.
    Ex: para num_layers=2, base_options=[100, 50, 20] -> [[100, 50], [100, 20], [50, 20]]
    """
    base_options = sorted(base_options, reverse=True)
    return [list(seq) for seq in itertools.permutations(base_options, num_layers)
            if all(seq[i] > seq[i+1] for i in range(len(seq) - 1))]

def run_experiment(model_name, model_flags, base_model_name,
                   hidden_channels, num_layers, dropout, lr, num_neighbors, common_args):
    """
    Executa um único experimento chamando main.py com os argumentos apropriados.
    """
    print(f"\n--- Iniciando Experimento ---")
    print(f"Modelo: {model_name}, Hidden: {hidden_channels}, Layers: {num_layers}, "
          f"Neighbors: {num_neighbors}, Dropout: {dropout}, LR: {lr}")

    # Construir o comando base
    command = ["python", "sage-batch.py"]

    # Adicionar argumentos comuns
    for arg, value in common_args.items():
        command.append(f"--{arg}")
        command.append(str(value))
    
    # O path para salvar os resultados agora é fixo para ablation studies
    # e inclui info do modelo e vizinhos para unicidade
    results_subdir = f"{base_model_name}_H{hidden_channels}_L{num_layers}_N{'x'.join(map(str, num_neighbors))}_D{str(dropout).replace('.', '')}_LR{str(lr).replace('.', '')}"
    full_results_path = os.path.join(BASE_RESULTS_PATH, results_subdir)
    Path(full_results_path).mkdir(parents=True, exist_ok=True) # Garante que a pasta existe

    command.append("--path")
    command.append(full_results_path)

    # Adicionar flags específicas do modelo (agregador)
    command.extend(model_flags)
    
    # Adicionar hiperparâmetros específicos da execução
    command.append(f"--hidden_channels")
    command.append(str(hidden_channels))
    command.append(f"--num_layers")
    command.append(str(num_layers))
    command.append(f"--dropout")
    command.append(str(dropout))
    command.append(f"--lr")
    command.append(str(lr))
    
    command.append(f"--num_neighbors")
    for n in num_neighbors:
        command.append(str(n))

    # Importante: Como você removeu o --emb_file e está usando learnable embeddings,
    # não precisamos mais passar esse argumento.
    # No entanto, se você quiser testar com features aprendidas E com features externas,
    # você precisaria de uma flag ou um argumento para alternar isso.
    # Para este script, assumimos que main.py vai gerar embeddings aprendíveis se não houver --emb_file.

    print(f"Executando comando: {' '.join(command)}")

    try:
        result = subprocess.run(command, check=True)
        print(f"--- Experimento {model_name} (H:{hidden_channels}, L:{num_layers}, N:{num_neighbors}) concluído com sucesso! ---")
    except subprocess.CalledProcessError as e:
        print(f"--- ERRO no Experimento {model_name} (H:{hidden_channels}, L:{num_layers}, N:{num_neighbors}): ---")
        print(f"Comando falhou com código de saída {e.returncode}")
        # print(f"Stdout:\n{e.stdout.decode()}")
        # print(f"Stderr:\n{e.stderr.decode()}")
    except Exception as e:
        print(f"--- ERRO inesperado ao executar {model_name} (H:{hidden_channels}, L:{num_layers}, N:{num_neighbors}): {e} ---")

if __name__ == "__main__":
    print(f"Iniciando ciclo de experimentos de ablation em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Gerar todas as combinações de hiperparâmetros
    param_combinations = list(itertools.product(
        HYPERPARAMETERS["hidden_channels"],
        HYPERPARAMETERS["num_layers"],
        HYPERPARAMETERS["dropout"],
        HYPERPARAMETERS["lr"]
    ))

    total_experiments = 0
    for model_key, model_info in MODEL_CONFIGS.items():
        for hidden_channels, num_layers, dropout, lr in param_combinations:
            # Gerar configurações de vizinhos para a camada atual
            num_neighbors_configs = generate_num_neighbors_configs(num_layers, HYPERPARAMETERS["base_num_neighbors_options"])
            for num_neighbors_config in num_neighbors_configs:
                total_experiments += 1

    current_experiment_count = 0
    for model_key, model_info in MODEL_CONFIGS.items():
        for hidden_channels, num_layers, dropout, lr in param_combinations:
            num_neighbors_configs = generate_num_neighbors_configs(num_layers, HYPERPARAMETERS["base_num_neighbors_options"])
            for num_neighbors_config in num_neighbors_configs:
                current_experiment_count += 1
                print(f"\n--- Executando experimento {current_experiment_count}/{total_experiments} ---")
                run_experiment(
                    model_key,
                    model_info["flags"],
                    model_info["base_name"], # Use o nome base para o caminho do arquivo
                    hidden_channels,
                    num_layers,
                    dropout,
                    lr,
                    num_neighbors_config,
                    COMMON_ARGS
                )
    
    print(f"\nTodos os experimentos de ablation concluídos em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Resultados salvos em '{BASE_RESULTS_PATH}/'")