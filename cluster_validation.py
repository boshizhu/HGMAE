def validate_clusters(h, labels, g, test_idx, numclass):
    """
    验证节点聚类结果

    参数:
    h: 节点嵌入向量
    labels: 节点真实标签
    g: 图结构
    test_idx: 测试节点索引
    numclass: 类别数

    返回:
    cluster_metrics: 聚类验证指标字典
    """
    import numpy as np
    import torch
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    from sklearn.cluster import KMeans

    # 获取测试节点的嵌入和标签
    test_embs = h[test_idx].detach().cpu().numpy()
    test_labels = labels[test_idx].cpu().numpy()
    num_clusters = int(numclass) + 1

    # 1. 使用KMeans获取聚类结果
    kmeans = KMeans(n_clusters=num_clusters, random_state=0)
    pred_clusters = kmeans.fit_predict(test_embs)
    centroids = kmeans.cluster_centers_

    # 2. 计算内部验证指标
    silhouette = silhouette_score(test_embs, pred_clusters)  # 轮廓系数，越大越好
    calinski = calinski_harabasz_score(test_embs, pred_clusters)  # Calinski-Harabasz指数，越大越好
    davies = davies_bouldin_score(test_embs, pred_clusters)  # Davies-Bouldin指数，越小越好

    # 3. 计算每个聚类的内聚性
    intra_cluster_dist = np.zeros(num_clusters)
    cluster_sizes = np.zeros(num_clusters)

    for i, cluster_id in enumerate(pred_clusters):
        dist = np.linalg.norm(test_embs[i] - centroids[cluster_id])
        intra_cluster_dist[cluster_id] += dist
        cluster_sizes[cluster_id] += 1

    # 避免除以零
    cluster_sizes = np.maximum(cluster_sizes, 1)
    avg_intra_cluster_dist = intra_cluster_dist / cluster_sizes

    # 4. 计算聚类间距离
    inter_cluster_dist = np.zeros((num_clusters, num_clusters))
    for i in range(num_clusters):
        for j in range(i + 1, num_clusters):
            inter_cluster_dist[i, j] = np.linalg.norm(centroids[i] - centroids[j])
            inter_cluster_dist[j, i] = inter_cluster_dist[i, j]

    # 5. 计算每个类别的F1分数
    from sklearn.metrics import f1_score
    f1_per_class = f1_score(test_labels, pred_clusters, average=None)

    # 6. 构建结果字典
    cluster_metrics = {
        'silhouette': silhouette,
        'calinski_harabasz': calinski,
        'davies_bouldin': davies,
        'avg_intra_cluster_dist': avg_intra_cluster_dist.tolist(),
        'avg_inter_cluster_dist': np.mean(inter_cluster_dist),
        'f1_per_class': f1_per_class.tolist(),
        'cluster_sizes': cluster_sizes.tolist()
    }

    return cluster_metrics, pred_clusters


def visualize_clusters(h, labels, test_idx, pred_clusters, output_file=None):
    """
    可视化聚类结果，对比预测聚类和真实标签

    参数:
    h: 节点嵌入向量
    labels: 节点真实标签
    test_idx: 测试节点索引
    pred_clusters: 预测的聚类标签
    output_file: 输出文件名
    """
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    import numpy as np

    # 使用t-SNE降维以便可视化
    test_embs = h[test_idx].detach().cpu().numpy()
    test_labels = labels[test_idx].cpu().numpy()

    tsne = TSNE(n_components=2, random_state=0)
    node_pos = tsne.fit_transform(test_embs)

    # 创建子图，分别显示真实标签和预测聚类
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 真实标签可视化
    color_map = plt.cm.get_cmap('tab10', len(np.unique(test_labels)))
    for label in np.unique(test_labels):
        idx = test_labels == label
        ax1.scatter(node_pos[idx, 0], node_pos[idx, 1], c=[color_map(label)], label=f'Class {label}', s=15, alpha=0.8)
    ax1.set_title('Ground Truth Labels')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # 预测聚类可视化
    for cluster in np.unique(pred_clusters):
        idx = pred_clusters == cluster
        ax2.scatter(node_pos[idx, 0], node_pos[idx, 1], c=[color_map(cluster)], label=f'Cluster {cluster}', s=15,
                    alpha=0.8)
    ax2.set_title('Predicted Clusters')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.show()

    return fig


def analyze_cluster_homogeneity(g, pred_clusters, test_idx, target='paper'):
    """
    分析聚类的同质性（节点之间的连接模式）

    参数:
    g: 图结构
    pred_clusters: 预测的聚类标签
    test_idx: 测试节点索引
    target: 目标节点类型

    返回:
    cluster_homogeneity: 聚类同质性字典
    """
    import torch
    import numpy as np

    num_clusters = len(np.unique(pred_clusters))
    cluster_homogeneity = {}

    # 获取目标节点类型的邻接矩阵
    adj_matrices = {}
    for etype in g.canonical_etypes:
        if etype[0] == target or etype[2] == target:
            src, dst = g.edges(etype=etype)
            adj_matrices[etype] = (src, dst)

    # 针对每个聚类计算内部连接密度和外部连接密度
    cluster_idx = {}
    for i, cluster in enumerate(pred_clusters):
        if cluster not in cluster_idx:
            cluster_idx[cluster] = []
        cluster_idx[cluster].append(test_idx[i].item())

    for cluster, nodes in cluster_idx.items():
        nodes_set = set(nodes)
        internal_edges = 0
        external_edges = 0

        for etype, (src, dst) in adj_matrices.items():
            src = src.cpu().numpy()
            dst = dst.cpu().numpy()

            for i in range(len(src)):
                s, d = src[i], dst[i]
                if s in nodes_set and d in nodes_set:
                    internal_edges += 1
                elif s in nodes_set or d in nodes_set:
                    external_edges += 1

        # 计算内部密度和外部密度
        n = len(nodes)
        max_internal = n * (n - 1) / 2  # 最大可能的内部边数
        max_external = n * (len(test_idx) - n)  # 最大可能的外部边数

        internal_density = internal_edges / max(max_internal, 1)  # 避免除以零
        external_density = external_edges / max(max_external, 1)  # 避免除以零

        modularity = internal_density - external_density

        cluster_homogeneity[cluster] = {
            'size': n,
            'internal_edges': internal_edges,
            'external_edges': external_edges,
            'internal_density': internal_density,
            'external_density': external_density,
            'modularity': modularity
        }

    return cluster_homogeneity


# Add these imports at the top of your file
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans


# Add this function to calculate silhouette coefficient
def calculate_silhouette(embeddings, labels, num_classes):
    """
    Calculate silhouette coefficient for the embeddings

    Parameters:
    embeddings (numpy.ndarray): Node embeddings
    labels (numpy.ndarray): True labels
    num_classes (int): Number of classes

    Returns:
    float: Silhouette coefficient using true labels
    float: Silhouette coefficient using K-means clustering
    """
    # Silhouette coefficient using true labels
    try:
        sil_true = silhouette_score(embeddings, labels)
    except:
        # If there's an issue (like only one label in the test set), return -1
        sil_true = -1

    # Silhouette coefficient using K-means clustering
    kmeans = KMeans(n_clusters=num_classes, random_state=0).fit(embeddings)
    cluster_labels = kmeans.labels_
    try:
        sil_kmeans = silhouette_score(embeddings, cluster_labels)
    except:
        sil_kmeans = -1

    return sil_true, sil_kmeans