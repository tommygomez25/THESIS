# Notas Tese

## Implementação

- Versões: torch 2.2.2+cu121 , cuda 12.1, torch geometric 2.6.1

- If you are embedding a graph that has an isolated node, the aggregation step in GraphSAGE can only draw information from the node itself. When all the properties of that node are 0.0, and the activation function is ReLU, this leads to an all-zero vector for that node. However, since GraphSAGE normalizes node embeddings using the L2-norm, and a zero vector cannot be normalized, we assign all-zero embeddings to such nodes under these special circumstances. In scenarios where you generate all-zero embeddings for orphan nodes, that may have impacts on downstream tasks such as nearest neighbor or other similarity algorithms. **It may be more appropriate to filter out these disconnected nodes prior to running GraphSAGE.**

- Investigar edge features que possam ser adicionadas, para além de anchor distance.

-  More layers result in more distant neighbors being considered for a node’s embedding.

- Average precision, AUC

- Tradeoff entre accuracy (test avaerage precision in %) e speed (time per epoch in sec) de diferentes modelos

- Hits@T

- Em online eval, cálculo de loss é mt mais rápido com melhor hardware, mas treino nao notei grande diferença

- Considerar communication events e association events?

## Anotações

- https://arxiv.org/pdf/2003.00982 : ver pagina 34,35,36

- Dynamic graph - time-varying structure and time-varying features

- Diferente de spatio-temporal graphs que tem time-varying features apenas

- Diferente de static graphs que não varia nada 

- Temporal graphs record the time of each node interaction, which is continuous in a realistic sense, and are also known as continuous-time dynamic graphs.

- DeepWalk preserva diferetnes ordens de network proximity e GCN preserva diferentes escalas de proximidade estrutural

-  Comparing GNNs to matrix factorization tells us whether models
leverage node features in addition to graph structure, as matrix factorization can be thought
of as feature-agnostic.

- https://arxiv.org/pdf/2003.00982  tem imagem boa de pipeline de formação de embeddings e mlp prediction 

-  "in the neighborhood aggregation of the GNN, the denser graphs would allow each node
to see more other nodes, leading to better learning of node embeddings for link prediction." : https://arxiv.org/pdf/2411.14711

- "Most GNNs follow a neighborhood information aggregation algorithm, where the representation of each node
in a graph is iteratively updated by aggregating the representations of its neighbors and its own" : https://arxiv.org/pdf/2411.14711

- "Each node’s representation learned by neighborhood aggregation-based GNNs lacks information
about the number of neighboring nodes of that node." : https://arxiv.org/pdf/2411.14711

- Reduziu variancia/desvio padrão dos resultados com uso do heart (gerar negative samples mais dificeis), nao consigo reproduzir os resultados obtidos... mas : https://openreview.net/pdf?id=YdjWXrdOTh

- "All of our experiments are conducted on four OGB link prediction datasets: ogbl-collab, ogbl-citation2,
ogbl-ppa, and ogbl-ddi [21]. The statistics of datasets are summarized in Table 2. All these datasets are
constructed based on real-world data, covering diverse realistic applications and spanning different scales
(4K - 3M nodes). OGB provides an official evaluation protocol. We completely follow it in the data splits and
evaluation metrics (i.e., Hits@50, MRR, Hits@100, and Hits@20 on ogbl-collab, ogbl-citation2, ogbl-ppa and
ogbl-ddi, respectively). We report the result on the test set, with mean and standard deviation computed
across 10 trials." : https://arxiv.org/pdf/2411.14711


- "In GNN-based link prediction models like Algorithm 2, node embeddings in a dense graph could
be better learned for link prediction than those in a sparse graph. Our explanation is as follows. In a dense
graph, a node often has a lot of neighboring nodes, thereby providing numerous opportunities for that node
to meet other nodes and encode link relationships of that node with these other nodes into its embedding
during the GNN training. In contrast, a sparse graph typically contains only a limited number of neighbors
for each node. For example, in the case where a node v has only one neighboring node w, the optimization of
the embedding of node v in a GNN would mainly rely on its neighbor w. As a result, the learned embedding
of node v would lack sufficient information to identify the relationships between node v and the majority of
the other nodes in the sparse graph because node v rarely or never sees them during the training process." : https://arxiv.org/pdf/2411.14711

-  https://arxiv.org/pdf/2411.14711 tem revisão de link prediction methods 

- "Firstly, we show that
aggregation-based GNNs inherently lack the ability to learn NCN-dependent structural information for
link prediction" : https://arxiv.org/pdf/2411.14711

- Página 13 tem tabela com resultados experimentais de todos os modelos em vários datasets.

- "the research of [31] which indicates that many link heuristics are designed for specific applications and may
perform well only on those specific graphs."

- For link prediction, we find that the combination of two nodes’ representations essentially
lacks the ability to capture information related to the number of common neighbors. This is mainly because
node-wise representations learned by GNNs inherently lack information about the number of neighbors of
each node, and most operations of combining two nodes’ representations (e.g., concatenation, Hadamard
production, etc.) also do not contain any behaviors of counting how many common neighbors between two
nodes. 

- GraphSage, an inductive method for learning
functions to compute node representations that can be generalized to unseen nodes. Sub-graph
embedding techniques learn to encode higher order graph structures into low dimensional vector
representations (Scarselli et al., 2009; Li et al., 2016; Dai et al., 2016). Further, various approaches to
use convolutional neural networks (Kipf & Welling, 2017; 2016; Bruna et al., 2014) over graphs have
been proposed to capture sophisticated feature information but are generally less scalable. Most
of these approaches only work with static graphs or can model evolving graphs without temporal
information : https://openreview.net/pdf?id=HyePrhR5KX

## Links Importantes

- https://medium.com/analytics-vidhya/ohmygraphs-graphsage-and-inductive-representation-learning-ea26d2835331 : unsupervised loss function bem explicada

- https://en.wikipedia.org/wiki/Graph_neural_network

- https://openreview.net/forum?id=HyePrhR5KX : **comentários revelam que implementação do DyRep não é reprodutível**; Experiments show some improvement compared to (Trivedi et al. 2017) but are limited to two datasets and it is unclear to what extend end the proposed method would help for a larger variety of datasets.; Many results are reported only on plots (e.g., Figure 2), so it's very hard to compare numerically to what we obtained. There are node features in the dataset, and the paper does not say if you use them or not.
 
- https://medium.com/stanford-cs224w/online-link-prediction-with-graph-neural-networks-46c1054f2aa4

- https://towardsdatascience.com/temporal-graph-learning-in-2023-d28d1640dbf2/

- https://arxiv.org/abs/1903.08889 ; https://ieeexplore.ieee.org/document/8852247 ; https://arxiv.org/abs/1909.05976 : aparentemente sao papers de link prediction em social networks

- https://dl.acm.org/doi/10.1145/3366423.3380073 ; https://dl.acm.org/doi/fullHtml/10.1145/3184558.3191526

- https://arxiv.org/abs/1803.04051

- https://arxiv.org/abs/2006.10637

- https://arxiv.org/abs/2002.07962

- https://arxiv.org/abs/1902.10191

- https://arxiv.org/pdf/2304.05729 : apresenta static graph modeling, dynamic graph modeling, transductive e inductive tasks

- https://medium.com/stanford-cs224w/predicting-drug-drug-interactions-using-graph-neural-networks-6a093cc59a33 : boa explicação de message passing, graphsage em particular, explica tabem pq se usa Hits@K, e graphSAGE+edge attr.

- https://arxiv.org/pdf/2411.14711 : página 10 tem métodos de link prediction 2024


- https://github.com/lustoo/OGB_link_prediction/blob/main/Link%20prediction%20with%20structural%20information.pdf : explicação de PPA e DDI datasets e melhoria ao GraphSAGE com heuristicas

- https://www.dropbox.com/scl/fi/cpffpemv78t1rj1fg8pzv/DEGNN_linkPrediction.pdf?rlkey=vcmkcqr8l458q265vnj3r9qpj&e=1&dl=0 : graphSAGE com melhoria que envolve distancia entre nós e boa explicação do que são GNNs e como se faz link prediction

- https://arxiv.org/pdf/2403.08613 : avaliação muito completa com vários datasets

- https://www.sciencedirect.com/science/article/pii/S1084804520301909

- https://www.sciencedirect.com/science/article/pii/S1877050916301259?via%3Dihub : bom para citar método heuristico usado em link prediction em redes dinamicas

- https://dl.acm.org/doi/10.1145/956863.956972

- https://www.sciencedirect.com/science/article/pii/S0378437120300856?via%3Dihub

- https://arxiv.org/pdf/2307.06104

- https://drive.google.com/drive/folders/1-f28ev0qf5FgaI5hBi6mjmVkQ9o3Srj9

