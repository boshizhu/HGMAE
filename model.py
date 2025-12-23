import torch
import torch.nn as nn
import torch.nn.functional as F
from layer import GraphConvolution

'''单层GCN'''
class HGNN_VAE(nn.Module):
    def __init__(self, hidden_dim, feats_dim_list, dropout, attn_drop, mp_num, num_class,indim,featsdim):
        super(HGNN_VAE, self).__init__()
        self.hidden_dim = hidden_dim
        self.fc_list = nn.ModuleList([nn.Linear(feats_dim, hidden_dim, bias=True) for feats_dim in feats_dim_list])
        for fc in self.fc_list:
            nn.init.xavier_normal_(fc.weight, gain=1.414)

        if dropout > 0:
            self.feat_drop = nn.Dropout(dropout)
        else:
            self.feat_drop = lambda x: x

        self.encoder = nn.ModuleList([GraphConvolution(hidden_dim, hidden_dim, dropout) for i in range(mp_num)])

        self.decoder = nn.ModuleList([InnerProductDecoder(dropout, act=lambda x: x) for i in range(mp_num)])
        self.predict3 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.sema_att = Inter_att(hidden_dim, attn_drop)
        self.predict2 = nn.ModuleList([Decoder(hidden_dim,indim) for i in range(mp_num)])
        self.predict = nn.Linear(hidden_dim, num_class, bias=True)
        self.predict1 = nn.Sequential(
            nn.Linear(hidden_dim, featsdim),
            nn.Tanh()
        )
    def forward(self, features, ADJ,z_pre):
        z_all=[]
        ADJ_2 = []
        feat = []
        for i in range(len(features)):
            feat.append(F.elu(self.feat_drop(self.fc_list[i](features[i]))))
        for i in range(len(ADJ)):#adj是元路径的列表
            z = self.encoder[i](feat[0], ADJ[i])

            adj = self.decoder[i](z)#Z*Z的转置
            z_all.append(z)
            ADJ_2.append(adj)#预测的邻接矩阵
        z_pre = self.predict3(z_pre)
        h_all =(self.sema_att(z_all))#语义及注意力融合
        x_pre = self.predict1(h_all)
        z_pre=self.predict1(z_pre)
        logit = self.predict(h_all)
        return ADJ_2, h_all, logit,x_pre,z_pre


'''内积操作重构A'''
class InnerProductDecoder(nn.Module):

    def __init__(self, dropout, act=F.elu):
        super(InnerProductDecoder, self).__init__()
        self.dropout = dropout
        self.act = act

    def forward(self, z):
        z = F.dropout(z, self.dropout, training=self.training)
        adj = self.act(torch.mm(z, z.t()))
        return adj  # /内积重建图



"""语义级注意力"""
class Inter_att(nn.Module):
    def __init__(self, hidden_dim, attn_drop):
        super(Inter_att, self).__init__()
        self.fc = nn.Linear(hidden_dim, hidden_dim, bias=True)
        nn.init.xavier_normal_(self.fc.weight, gain=1.414)

        self.tanh = nn.Tanh()
        self.att = nn.Parameter(torch.empty(size=(1, hidden_dim)), requires_grad=True)
        nn.init.xavier_normal_(self.att.data, gain=1.414)

        self.softmax = nn.Softmax(dim=0)
        if attn_drop:
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            self.attn_drop = lambda x: x

    def forward(self, embeds):
        beta = []
        attn_curr = self.attn_drop(self.att)
        for embed in embeds:
            sp = self.tanh(self.fc(embed)).mean(dim=0)
            beta.append(attn_curr.matmul(sp.t()))
        beta = torch.cat(beta, dim=-1).view(-1)
        beta = self.softmax(beta)
        # print("sc ", beta.data.cpu().numpy())  # 语义级注意力
        z_mc = 0
        for i in range(len(embeds)):
            z_mc += embeds[i] * beta[i]
        return z_mc


class Decoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, hidden_dim)

    def forward(self, features):
        x = F.relu(self.fc1(features))
        x = self.fc2(x)
        return x