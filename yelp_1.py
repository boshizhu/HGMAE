import argparse
import torch
from tools import evaluate_results_nc
from pytorchtools import EarlyStopping
from load_data import load_YELP_data
import numpy as np
import random
from model import HGNN_VAE
import torch.nn.functional as F
import warnings
import scipy.sparse as sp
import torch.nn as nn
import networkx as nx
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
from cluster_validation import calculate_silhouette

'''计算网络模块度'''


def calculate_modularity(adj_matrix, communities):
    """
    计算给定网络中社区划分的模块度

    参数:
    adj_matrix (torch.Tensor): 邻接矩阵
    communities (dict or numpy.ndarray): 节点到社区ID的映射，或者是社区标签数组

    返回:
    float: 模块度值
    """
    # 将邻接矩阵转换为NetworkX图
    adj_np = adj_matrix.cpu().numpy()
    G = nx.from_numpy_array(adj_np)

    # 确保communities是字典格式
    if not isinstance(communities, dict):
        communities = {i: int(communities[i]) for i in range(len(communities))}

    # 将社区划分转换为社区列表格式
    community_lists = {}
    for node, comm_id in communities.items():
        if comm_id not in community_lists:
            community_lists[comm_id] = []
        community_lists[comm_id].append(node)

    # 计算模块度
    modularity = nx.community.modularity(G, community_lists.values())
    return modularity


'''设置随机种子'''


def set_random_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def position_loss(pred_feats, true_feats):
    loss = 1 - (pred_feats * true_feats).sum() / (torch.norm(pred_feats) * torch.norm(true_feats))
    return loss


'''计算VAE损失'''


def loss_function(preds, labels):
    pos_weight = float(labels.shape[0] * labels.shape[0] - labels.sum()) / labels.sum()
    norm = labels.shape[0] * labels.shape[0] / float((labels.shape[0] * labels.shape[0] - labels.sum()) * 2)
    zero = torch.zeros(preds.shape[0]).cuda()

    pos_weight = zero + pos_weight
    cost = norm * F.binary_cross_entropy_with_logits(preds, labels, pos_weight=pos_weight)
    return cost


'''剪枝操作'''


def edge_deletion(adj, drop_r):
    edge_index = np.array(np.nonzero(adj))
    half_edge_index = edge_index[:, edge_index[0, :] < edge_index[1, :]]
    num_edge = half_edge_index.shape[1]
    samples = np.random.choice(num_edge, size=int(drop_r * num_edge), replace=False)
    dropped_edge_index = half_edge_index[:, samples].T
    adj[dropped_edge_index[:, 0], dropped_edge_index[:, 1]] = 0.
    adj[dropped_edge_index[:, 1], dropped_edge_index[:, 0]] = 0.
    return adj


'''主函数'''


def main(args):
    ADJ, features, labels, num_classes, train_idx, val_idx, test_idx = load_YELP_data()
    labels = labels.to(args['device'])
    in_dims = [feature.shape[1] for feature in features]  # 得到每种节点特征的维度
    indim = features[0].shape[0]
    z_pre1 = sp.load_npz("D:\工作\任务\yelp\matepath2vec_blb.npz").A
    z_pre2 = sp.load_npz("D:\工作\任务\yelp\matepath2vec_bub.npz").A
    z_pre3 = sp.load_npz("D:\工作\任务\yelp\matepath2vec_bsb.npz").A
    z_pre1 = torch.FloatTensor(z_pre1).cuda()
    z_pre2 = torch.FloatTensor(z_pre2).cuda()
    z_pre3 = torch.FloatTensor(z_pre3).cuda()
    z_pre = torch.cat((z_pre1, z_pre2, z_pre3), 1)
    z_pre = z_pre.cuda()
    z_pre = z_pre[0:2614, :]
    x_ture = features[0].cuda()
    featsdim = features[0].shape[1]
    ADJ = [graph.to(args['device']) for graph in ADJ]
    features = [feature.to(args['device']) for feature in features]
    svm_macro_avg = np.zeros((7,), dtype=np.float64)
    svm_micro_avg = np.zeros((7,), dtype=np.float64)
    nmi_avg = 0
    ari_avg = 0
    sil_true_avg = 0
    sil_kmeans_avg = 0
    modularity_true_avg = 0  # 新增：使用真实标签的模块度平均值
    modularity_kmeans_avg = 0  # 新增：使用K-means聚类的模块度平均值

    print('start train with repeat = {}\n'.format(args['repeat']))

    for cur_repeat in range(args['repeat']):
        print('cur_repeat = {}   ==============================================================='.format(cur_repeat))
        model = HGNN_VAE(args['hidden_units'], in_dims, args['feat_drop'], args['att_drop'], len(ADJ), num_classes,
                         indim, featsdim).to(args['device'])
        early_stopping = EarlyStopping(patience=args['patience'], verbose=True,
                                       save_path='checkpoint/checkpoint_{}.pt'.format(args['dataset']))
        loss_fcn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args['lr'], weight_decay=args['weight_decay'])
        mse = nn.MSELoss()
        drop_rate = [0, 0, 0]
        for epoch in range(args['num_epochs']):
            # mask_v1, _ = get_feat_mask(features[0], 0.1)  # 设置锚视角下的特征遮蔽
            # features[0] = features[0] * (1 - mask_v1).to(args['device'])
            '''图剪枝'''
            # ADJ2 = ADJ.copy()
            # for i in range(len(ADJ2)):
            #     ADJ2[i] = edge_deletion(ADJ2[i].numpy(), drop_rate[i])
            #     ADJ2[i] = torch.from_numpy(ADJ2[i]).type(torch.FloatTensor)
            #     ADJ2[i] = F.normalize(ADJ2[i], dim=1, p=2)

            lam = 1  # 调整半监督和自监督的比例，lam为1的时候，为自监督模型。
            a = 0.2
            model.train()
            ADJ2, h, logits, x_pre, topo_pre = model(features, ADJ, z_pre)
            vae_loss = 0
            for i in range(len(ADJ)):
                vae_loss = vae_loss + loss_function(preds=ADJ2[i], labels=ADJ[i])
            vae_loss = vae_loss / len(ADJ)
            mse_loss = position_loss(x_pre, features[0])
            topo_loss = position_loss(topo_pre, x_ture)
            # cross_loss = loss_fcn(logits[train_idx], labels[train_idx])
            loss = a * vae_loss + (1 - a) * (mse_loss + topo_loss)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            model.eval()
            ADJ2, h, logits, x_pre, topo_pre = model(features, ADJ, z_pre)
            vae_loss = 0
            for i in range(len(ADJ)):
                vae_loss = vae_loss + loss_function(preds=ADJ2[i], labels=ADJ[i])
            vae_loss = vae_loss / len(ADJ)
            mse_loss = position_loss(x_pre, features[0])
            topo_loss = position_loss(topo_pre, x_ture)
            Val_loss = a * vae_loss + (1 - a) * mse_loss + topo_loss

            test_loss = loss_fcn(logits[test_idx], labels[test_idx])
            print('Epoch{:d}| Train Loss{:.4f}| Val Loss{:.4f}| Test Loss{:.4f}'.format(epoch + 1, loss.item(),
                                                                                        Val_loss.item(),
                                                                                        test_loss.item()))
            early_stopping(Val_loss.data.item(), model)
            if early_stopping.early_stop:
                print('Early stopping!')
                break
        model.load_state_dict(torch.load('checkpoint/checkpoint_{}.pt'.format(args['dataset'])))
        model.eval()
        ADJ2, h, logits, x_pre, _ = model(features, ADJ, z_pre)

        test_embeddings = h[test_idx].detach().cpu().numpy()
        test_labels = labels[test_idx].cpu().numpy()

        # 评估嵌入质量
        svm_macro, svm_micro, nmi, ari = evaluate_results_nc(test_embeddings, test_labels, int(labels.max()) + 1)

        # 计算轮廓系数
        sil_true, sil_kmeans = calculate_silhouette(test_embeddings, test_labels, int(labels.max()) + 1)
        print('Silhouette (True Labels): {:.6f}'.format(sil_true))
        print('Silhouette (K-means): {:.6f}'.format(sil_kmeans))

        # 新增：计算模块度
        # 创建K-means聚类
        kmeans = KMeans(n_clusters=int(labels.max()) + 1, random_state=args['seed'])
        kmeans_labels = kmeans.fit_predict(test_embeddings)

        # 创建节点到社区ID的映射
        true_communities = {i: int(test_labels[i]) for i in range(len(test_labels))}
        kmeans_communities = {i: int(kmeans_labels[i]) for i in range(len(kmeans_labels))}

        # 计算模块度 - 使用第一个邻接矩阵来计算
        # 注意：取测试集对应的邻接子矩阵
        adj_submatrix = ADJ[0][test_idx][:, test_idx]  # 提取测试节点之间的邻接矩阵

        modularity_true = calculate_modularity(adj_submatrix, true_communities)
        modularity_kmeans = calculate_modularity(adj_submatrix, kmeans_communities)

        print('Modularity (True Labels): {:.6f}'.format(modularity_true))
        print('Modularity (K-means): {:.6f}'.format(modularity_kmeans))

        # 累加结果
        svm_macro_avg = svm_macro_avg + svm_macro
        svm_micro_avg = svm_micro_avg + svm_micro
        nmi_avg += nmi
        ari_avg += ari
        sil_true_avg += sil_true
        sil_kmeans_avg += sil_kmeans
        modularity_true_avg += modularity_true
        modularity_kmeans_avg += modularity_kmeans

    # 计算平均结果
    svm_macro_avg = svm_macro_avg / args['repeat']
    svm_micro_avg = svm_micro_avg / args['repeat']
    nmi_avg /= args['repeat']
    ari_avg /= args['repeat']
    sil_true_avg /= args['repeat']
    sil_kmeans_avg /= args['repeat']
    modularity_true_avg /= args['repeat']
    modularity_kmeans_avg /= args['repeat']

    print('---\nThe average of {} results:'.format(args['repeat']))
    print('Macro-F1: ' + ', '.join(['{:.6f}'.format(macro_f1) for macro_f1 in svm_macro_avg]))
    print('Micro-F1: ' + ', '.join(['{:.6f}'.format(micro_f1) for micro_f1 in svm_micro_avg]))
    print('NMI: {:.6f}'.format(nmi_avg))
    print('ARI: {:.6f}'.format(ari_avg))
    print('Silhouette (True Labels): {:.6f}'.format(sil_true_avg))
    print('Silhouette (K-means): {:.6f}'.format(sil_kmeans_avg))
    print('Modularity (True Labels): {:.6f}'.format(modularity_true_avg))
    print('Modularity (K-means): {:.6f}'.format(modularity_kmeans_avg))
    print('all finished')

    # 将结果写入文件
    with open('results_{}.txt'.format(args['dataset']), 'a') as file:
        file.write('Dataset: {}\n'.format(args['dataset']))
        file.write('Seed: {}\n'.format(args['seed']))
        file.write('Macro-F1: ' + ', '.join(['{:.6f}'.format(macro_f1) for macro_f1 in svm_macro_avg]) + '\n')
        file.write('Micro-F1: ' + ', '.join(['{:.6f}'.format(micro_f1) for micro_f1 in svm_micro_avg]) + '\n')
        file.write('NMI: {:.6f}\n'.format(nmi_avg))
        file.write('ARI: {:.6f}\n'.format(ari_avg))
        file.write('Silhouette (True Labels): {:.6f}\n'.format(sil_true_avg))
        file.write('Silhouette (K-means): {:.6f}\n'.format(sil_kmeans_avg))
        file.write('Modularity (True Labels): {:.6f}\n'.format(modularity_true_avg))
        file.write('Modularity (K-means): {:.6f}\n'.format(modularity_kmeans_avg))
        file.write('-' * 50 + '\n')


if __name__ == '__main__':
    for i in range(1):
        parser = argparse.ArgumentParser(description='这是HGNN_VAE模型')
        parser.add_argument('--dataset', default='DBLP', help='数据集')
        parser.add_argument('--lr', default=0.002, help='学习率')
        parser.add_argument('--weight_decay', default=0, help='权重衰减')
        parser.add_argument('--hidden_units', default=64, help='隐藏层数')
        parser.add_argument('--att_drop', default=0.5, help='注意力丢弃率')
        parser.add_argument('--feat_drop', default=0.5, help='特征丢弃率')
        parser.add_argument('--num_epochs', default=1000, help='最大迭代次数')
        parser.add_argument('--patience', type=int, default=15, help='耐心值')
        parser.add_argument('--seed', type=int, default=123 + i, help='随机种子')
        parser.add_argument('--device', type=str, default='cuda:0', help='使用cuda:0或者cpu')
        parser.add_argument('--repeat', type=int, default=1, help='重复训练和测试次数')
        args = parser.parse_args().__dict__
        set_random_seed(args['seed'])
        print(args)
        main(args)