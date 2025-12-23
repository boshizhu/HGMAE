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
import warnings
import scipy.sparse as sp
import torch.nn as nn
warnings.filterwarnings("ignore")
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

    pos_weight = zero+pos_weight
    cost = norm * F.binary_cross_entropy_with_logits(preds, labels, pos_weight=pos_weight)
    return cost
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
        svm_macro, svm_micro, nmi, ari = evaluate_results_nc(h[test_idx].detach().cpu().numpy(),
                                                             labels[test_idx].cpu().numpy(),
                                                             int(labels.max()) + 1)  # 使用SVM评估节点
        svm_macro_avg = svm_macro_avg + svm_macro
        svm_micro_avg = svm_micro_avg + svm_micro
        nmi_avg += nmi
        ari_avg += ari
    svm_macro_avg = svm_macro_avg / args['repeat']
    svm_micro_avg = svm_micro_avg / args['repeat']
    nmi_avg /= args['repeat']
    ari_avg /= args['repeat']
    print('---\nThe average of {} results:'.format(args['repeat']))
    print('Macro-F1: ' + ', '.join(['{:.6f}'.format(macro_f1) for macro_f1 in svm_macro_avg]))
    print('Micro-F1: ' + ', '.join(['{:.6f}'.format(micro_f1) for micro_f1 in svm_micro_avg]))
    print('NMI: {:.6f}'.format(nmi_avg))
    print('ARI: {:.6f}'.format(ari_avg))
    print('all finished')
    with open('yelp.txt', 'a') as file:
        file.write(str(args['dataset']) + '\n')
        file.write(str('ALL') + '\n')
        # file.write(str('w1') + str(':') + str(args['margin1']) + '\n')
        # file.write(str('w2') + str(':') + str(args['margin2']) + '\n')
        # file.write(str('mask') + str(':') + str(args['mask']) + '\n')
        # file.write(str('w2') + str(':') + str(args['w_ToPo']) + '\n')
        file.write(str('Macro-F1:') + str(svm_macro_avg[0]) + '\n')
        file.write(str('Micro-F1:') + str(svm_micro_avg[0]) + '\n')

        file.write(str('NMI:') + str(nmi_avg) + '\n')
        file.write(str('ARI:') + str(ari_avg) + '\n')

if __name__ == '__main__':
    for i in range(5):
        parser = argparse.ArgumentParser(description='这是HGNN_VAE模型')
        parser.add_argument('--dataset', default='DBLP', help='数据集')
        parser.add_argument('--lr', default=0.002, help='学习率')
        parser.add_argument('--weight_decay', default=0, help='权重衰减')
        parser.add_argument('--hidden_units', default=64, help='隐藏层数')
        parser.add_argument('--att_drop', default=0.5, help='注意力丢弃率')
        parser.add_argument('--feat_drop', default=0.5, help='特征丢弃率')
        parser.add_argument('--num_epochs', default=1000, help='最大迭代次数')
        parser.add_argument('--patience', type=int, default=15, help='耐心值')
        parser.add_argument('--seed', type=int, default=123+i, help='随机种子')
        parser.add_argument('--device', type=str, default='cuda:0', help='使用cuda:0或者cpu')
        parser.add_argument('--repeat', type=int, default=1, help='重复训练和测试次数')
        args = parser.parse_args().__dict__
        set_random_seed(args['seed'])
        print(args)
        main(args)
