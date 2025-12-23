import argparse
import torch
from tools import evaluate_results_nc
from pytorchtools import EarlyStopping
from load_data import load_ACM_data
import numpy as np
import random
from model import HGNN_VAE
import torch.nn.functional as F
import warnings
import torch.nn as nn
from cluster_validation import calculate_silhouette
warnings.filterwarnings("ignore")
def get_feat_mask(features, mask_rate):#这里是进行数据增强中的特征遮蔽
    feat_node = features.shape[1]#得到特征的维度
    mask = torch.zeros(features.shape)#构建一个和节点特征矩阵同样大小的空矩阵，后面用于存放特征遮蔽后的特征矩阵
    samples = np.random.choice(feat_node, size=int(feat_node * mask_rate), replace=False)#从特征维度中选择一定比率，不重复选择
    mask[:, samples] = 1#将选择的维度变成1（猜测原始特征就是0和1）
    return mask, samples
'''设置随机种子'''
def set_random_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

'''剪枝操作'''
def edge_deletion(adj, drop_r):
    edge_index = np.array(np.nonzero(adj))
    half_edge_index = edge_index[:, edge_index[0,:] < edge_index[1,:]]
    num_edge = half_edge_index.shape[1]
    samples = np.random.choice(num_edge, size=int(drop_r * num_edge), replace=False)
    dropped_edge_index = half_edge_index[:, samples].T
    adj[dropped_edge_index[:,0],dropped_edge_index[:,1]] = 0.
    adj[dropped_edge_index[:,1],dropped_edge_index[:,0]] = 0.
    return adj
def position_loss(pred_feats, true_feats):
    loss = 1 - (pred_feats * true_feats).sum() / (torch.norm(pred_feats) * torch.norm(true_feats))
    return loss
'''计算VAE损失'''
def loss_function(preds, labels):
    pos_weight = float(labels.shape[0] * labels.shape[0] - labels.sum()) / labels.sum()
    norm = labels.shape[0] * labels.shape[0] / float((labels.shape[0] * labels.shape[0] - labels.sum()) * 2)
    zero = torch.zeros(preds.shape[0]).cuda()

    pos_weight = zero+pos_weight
    cost = norm * F.binary_cross_entropy_with_logits(preds, labels, pos_weight=pos_weight)
    return cost

'''主函数'''
def main(args):
    ADJ, features, labels, num_classes, train_idx, val_idx, test_idx, type_mask = load_ACM_data()
##########################################################
    # features_0 = features[0]
    # zero_ratio = args['mask']
    # # 比例，例如 0.3 表示 30%
    # n_nodes = features_0.shape[0]
    # # 计算要设置为零的节点数量
    # num_nodes_to_zero = int(n_nodes * zero_ratio)
    #
    # # 随机选择要设置为零的节点索引
    # random_indices = np.random.choice(n_nodes, size=num_nodes_to_zero, replace=False)
    #
    # # 将选择的节点特征设置为零
    # features_0[random_indices] = 0
    # features[0] = features_0
    # ##########################################################


    x_ture=features[0].cuda()
    z_pre = np.load(
        'D:\代码下载\异质图代码\HGNN-AC-main\HGNN-AC-main\data\preprocessed\ACM_processed\metapath2vec_emb.npy')
    z_pre = torch.FloatTensor(z_pre).cuda()
    z_pre = z_pre[0:4019, :]
    labels = labels.to(args['device'])
    featsdim = features[0].shape[1]
    in_dims = [feature.shape[1] for feature in features]  # 得到每种节点特征的维度
    ADJ = [graph.to(args['device']) for graph in ADJ]
    features = [feature.to(args['device']) for feature in features]
    indim=features[0].shape[0]
    svm_macro_avg = np.zeros((7,), dtype=np.float64)
    svm_micro_avg = np.zeros((7,), dtype=np.float64)
    nmi_avg = 0
    ari_avg = 0
    sil_true_avg = 0
    sil_kmeans_avg = 0
    print('start train with repeat = {}\n'.format(args['repeat']))
    for cur_repeat in range(args['repeat']):
        print('cur_repeat = {}   ==============================================================='.format(cur_repeat))
        model = HGNN_VAE(args['hidden_units'], in_dims, args['feat_drop'], args['att_drop'], len(ADJ), num_classes,indim,featsdim).to(args['device'])
        early_stopping = EarlyStopping(patience=args['patience'], verbose=True, save_path='checkpoint/checkpoint_{}.pt'.format(args['dataset']))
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
            a=0.2
            model.train()
            ADJ2, h, logits,x_pre,topo_pre = model(features, ADJ,z_pre)
            vae_loss = 0
            for i in range(len(ADJ)):
                vae_loss = vae_loss + loss_function(preds=ADJ2[i], labels=ADJ[i])
            vae_loss = vae_loss/len(ADJ)
            mse_loss=position_loss(x_pre,features[0])
            topo_loss = position_loss(topo_pre, x_ture)
            #cross_loss = loss_fcn(logits[train_idx], labels[train_idx])
            loss = a*vae_loss +(1-a)*(mse_loss+topo_loss)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            model.eval()
            ADJ2, h, logits,x_pre,topo_pre = model(features, ADJ,z_pre)
            vae_loss = 0
            for i in range(len(ADJ)):
                vae_loss = vae_loss + loss_function(preds=ADJ2[i], labels=ADJ[i])
            vae_loss = vae_loss / len(ADJ)
            mse_loss = position_loss(x_pre, features[0])
            topo_loss = position_loss(topo_pre, x_ture)
            Val_loss = a*vae_loss +(1-a)*mse_loss+topo_loss

            test_loss = loss_fcn(logits[test_idx], labels[test_idx])
            print('Epoch{:d}| Train Loss{:.4f}| Val Loss{:.4f}| Test Loss{:.4f}'.format(epoch + 1, loss.item(), Val_loss.item(), test_loss.item()))
            early_stopping(Val_loss.data.item(), model)
            if early_stopping.early_stop:
                print('Early stopping!')
                break
        model.load_state_dict(torch.load('checkpoint/checkpoint_{}.pt'.format(args['dataset'])))
        model.eval()
        ADJ2, h, logits,x_pre,_ = model(features, ADJ,z_pre)

        test_embeddings = h[test_idx].detach().cpu().numpy()
        test_labels = labels[test_idx].cpu().numpy()

        # 评估嵌入质量
        svm_macro, svm_micro, nmi, ari = evaluate_results_nc(test_embeddings, test_labels, int(labels.max()) + 1)

        # 计算轮廓系数
        sil_true, sil_kmeans = calculate_silhouette(test_embeddings, test_labels, int(labels.max()) + 1)
        print('Silhouette (True Labels): {:.6f}'.format(sil_true))
        print('Silhouette (K-means): {:.6f}'.format(sil_kmeans))

        # 累加结果
        svm_macro_avg = svm_macro_avg + svm_macro
        svm_micro_avg = svm_micro_avg + svm_micro
        nmi_avg += nmi
        ari_avg += ari
        sil_true_avg += sil_true
        sil_kmeans_avg += sil_kmeans

        # 计算平均结果
    svm_macro_avg = svm_macro_avg / args['repeat']
    svm_micro_avg = svm_micro_avg / args['repeat']
    nmi_avg /= args['repeat']
    ari_avg /= args['repeat']
    sil_true_avg /= args['repeat']
    sil_kmeans_avg /= args['repeat']

    print('---\nThe average of {} results:'.format(args['repeat']))
    print('Macro-F1: ' + ', '.join(['{:.6f}'.format(macro_f1) for macro_f1 in svm_macro_avg]))
    print('Micro-F1: ' + ', '.join(['{:.6f}'.format(micro_f1) for micro_f1 in svm_micro_avg]))
    print('NMI: {:.6f}'.format(nmi_avg))
    print('ARI: {:.6f}'.format(ari_avg))
    print('Silhouette (True Labels): {:.6f}'.format(sil_true_avg))
    print('Silhouette (K-means): {:.6f}'.format(sil_kmeans_avg))
    print('all finished')

    # 将结果写入文件
    # with open('acm.txt', 'a') as file:
    #     file.write(str(args['dataset']) + '\n')
    #     file.write(str('ALL') + '\n')
    #     file.write(str('Macro-F1:') + str(svm_macro_avg[0]) + '\n')
    #     file.write(str('Micro-F1:') + str(svm_micro_avg[0]) + '\n')
    #     file.write(str('NMI:') + str(nmi_avg) + '\n')
    #     file.write(str('ARI:') + str(ari_avg) + '\n')
    #     file.write(str('Silhouette (True):') + str(sil_true_avg) + '\n')
    #     file.write(str('Silhouette (K-means):') + str(sil_kmeans_avg) + '\n')

    #return (svm_macro_avg[0], svm_micro_avg[0], nmi_avg, ari_avg, sil_true_avg, sil_kmeans_avg)

if __name__ == '__main__':
    a = []
    b = []
    c = []
    d = []
    for i in range(1):
        for j in range(1):
            print("当前第", str(i + j), "次==========================================================================")
            parser = argparse.ArgumentParser(description='这是HGNN_VAE模型')
            parser.add_argument('--dataset', default='ACM', help='数据集')
            parser.add_argument('--lr', default=0.002, help='学习率')
            parser.add_argument('--weight_decay', default=0.0003, help='权重衰减')#0.0003
            parser.add_argument('--hidden_units', default=64, help='隐藏层数')
            parser.add_argument('--att_drop', default=0.5, help='注意力丢弃率')
            parser.add_argument('--feat_drop', default=0.5, help='特征丢弃率')
            parser.add_argument('--num_epochs', default=1000, help='最大迭代次数')
            parser.add_argument('--patience', type=int, default=10, help='耐心值')
            parser.add_argument('--mask', type=int, default=0.1 + i * 0.1, help='重复训练和测试次数')
            parser.add_argument('--seed', type=int, default=123+j, help='随机种子')
            parser.add_argument('--device', type=str, default='cuda:0', help='使用cuda:0或者cpu')
            parser.add_argument('--repeat', type=int, default=1, help='重复训练和测试次数')
            args = parser.parse_args().__dict__
            set_random_seed(args['seed'])
            print(args)
            main(args)
        #     a.append(Macro_F1 * 100)
        #     b.append(Micro_F1 * 100)
        #     c.append(nmi)
        #     d.append(ari)
        # MacroF1 = np.mean(a)
        # MicroF1 = np.mean(b)
        # NMI = np.mean(c)
        # ARI = np.mean(d)
        # var_Macro = np.std(a)
        # var_Micro = np.std(b)
        # print("Macro-F1:", MacroF1, "方差：", var_Macro)
        # print("Micro-F1:", MicroF1, "方差：", var_Micro)
        # print("NMI:", NMI)
        # print("ARI:", ARI)
        # with open('results_acm_yuan.txt', 'a') as file:
        #     file.write(str(args['dataset']) + '\n')
        #     file.write(str('ALL') + '\n')
        #     # file.write(str('w1') + str(':') + str(args['margin1']) + '\n')
        #     # file.write(str('w2') + str(':') + str(args['margin2']) + '\n')
        #     #file.write(str('mask') + str(':') + str(args['mask']) + '\n')
        #     # file.write(str('w2') + str(':') + str(args['w_ToPo']) + '\n')
        #     file.write(str('Macro-F1:') + str(MacroF1) + '\n' + str("std:") + str(var_Macro) + '\n')
        #     file.write(str('Micro-F1:') + str(MicroF1) + '\n' + str("std:") + str(var_Micro) + '\n')
        #
        #     file.write(str('NMI:') + str(NMI) + '\n')
        #     file.write(str('ARI:') + str(ARI) + '\n')