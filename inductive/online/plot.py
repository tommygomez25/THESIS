import pickle
import matplotlib.pyplot as plt
import numpy as np

# Usar estilo clássico como base
plt.style.use('classic')

# Estilo recomendado para dissertação (sem seaborn)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Computer Modern Roman"],
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.0,
})

# Carregar os dados .pkl
with open("./dataset/online_init_3841-online_nodes_160-split_0.4_0.4_0.1_0.1-seed_0.pkl", "rb") as f:
    data = pickle.load(f)

# Extrair número de arestas de teste por nó
online_nodes_data = data["online"]
test_edges_per_node = [v['test'].shape[0] for v in online_nodes_data.values()]
test_counts = np.array(test_edges_per_node)

print(f"Total test edges: {test_counts.sum()}")

# mean, max, min
print(f"Mean test edges per node: {test_counts.mean()}")
print(f"Max test edges per node: {test_counts.max()}")
print(f"Min test edges per node: {test_counts.min()}")

# Criar boxplot
fig, ax = plt.subplots(figsize=(6, 4))
ax.boxplot(test_counts,
           patch_artist=True,
           boxprops=dict(facecolor='lightgray', color='black'),
           capprops=dict(color='black'),
           whiskerprops=dict(color='black'),
           flierprops=dict(marker='o', markersize=4, markerfacecolor='gray', markeredgecolor='black'),
           medianprops=dict(color='black'))

# Etiquetas e título
ax.set_ylabel("Number of Test Edges")
ax.set_xticks([1])
ax.set_xticklabels(["Online Nodes"])

# Aparência clean
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig("test_edge_distribution.pdf")  # Grava com qualidade para dissertação
plt.show()
