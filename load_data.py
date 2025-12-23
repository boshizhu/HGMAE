import numpy as np
import scipy
import torch
import torch.nn.functional as F
import scipy.sparse as sp

def load_DBLP_data(prefix=r'.\data\DBLP_L'):
    features_0 = scipy.sparse.load_npz(prefix + '/features_0.npz').toarray()#a
    features_1 = scipy.sparse.load_npz(prefix + '/features_1.npz').toarray()#p
    features_2 = np.load(prefix + '/features_2.npy')#t
    features_3 = np.eye(20)#c
    features_0 = torch.FloatTensor(features_0)
    features_1 = torch.FloatTensor(features_1)
    features_2 = torch.FloatTensor(features_2)
    features_3 = torch.FloatTensor(features_3)
    features = [features_0, features_1, features_2, features_3]

    labels = np.load(prefix + '/labels.npy')
    labels = torch.LongTensor(labels)

    train_val_test_idx = np.load(prefix + '/train_val_test_idx.npz')
    train_idx = train_val_test_idx['train_idx']
    val_idx = train_val_test_idx['val_idx']
    test_idx = train_val_test_idx['test_idx']

    type_mask = np.load(prefix + '/node_types.npy')
    num_classes = 4

    '''加载元图级信息'''
    APA = scipy.sparse.load_npz(prefix + '/apa.npz').A
    APA = torch.from_numpy(APA).type(torch.FloatTensor)
    APA = F.normalize(APA, dim=1, p=2)

    APTPA = scipy.sparse.load_npz(prefix + '/aptpa.npz').A
    APTPA = torch.from_numpy(APTPA).type(torch.FloatTensor)
    APTPA = F.normalize(APTPA, dim=1, p=2)

    APCPA = scipy.sparse.load_npz(prefix + '/apvpa.npz').A
    APCPA = torch.from_numpy(APCPA).type(torch.FloatTensor)
    APCPA = F.normalize(APCPA, dim=1, p=2)

    ADJ = [APA, APTPA, APCPA]  # 注意这里的图有语义强度

    return ADJ, features, labels, num_classes, train_idx, val_idx, test_idx, type_mask
def load_ACM_data(prefix=r'.\data\ACM'):
    features_0 = scipy.sparse.load_npz(prefix + '/features_0.npz').toarray()#P
    features_1 = scipy.sparse.load_npz(prefix + '/features_1.npz').toarray()#A
    features_2 = scipy.sparse.load_npz(prefix + '/features_2.npz').toarray()#S

    features_0 = torch.FloatTensor(features_0)
    features_1 = torch.FloatTensor(features_1)
    features_2 = torch.FloatTensor(features_2)
    features_0 = F.normalize(features_0, dim=1, p=2)
    features = [features_0, features_1, features_2]

    labels = np.load(prefix + '/labels.npy')
    labels = torch.LongTensor(labels)

    train_val_test_idx = np.load(prefix + '/train_val_test_idx.npz')
    train_idx = train_val_test_idx['train_idx']
    val_idx = train_val_test_idx['val_idx']
    test_idx = train_val_test_idx['test_idx']

    type_mask = np.load(prefix + '/node_types.npy')
    num_classes = 3

    '''加载元图级信息'''
    PAP = scipy.sparse.load_npz(prefix + '/pap.npz').A
    PAP = torch.from_numpy(PAP).type(torch.FloatTensor)
    # PAP = PAP - torch.diag_embed(torch.diag(PAP))  # 去自环
    PAP = F.normalize(PAP, dim=1, p=2)  # 2范数按行归一化

    PSP = scipy.sparse.load_npz(prefix + '/psp.npz').A
    PSP = torch.from_numpy(PSP).type(torch.FloatTensor)
    # PSP = PSP - torch.diag_embed(torch.diag(PSP))  # 去自环
    PSP = F.normalize(PSP, dim=1, p=2)
    ADJ1 = scipy.sparse.load_npz(prefix + '/adjM.npz').A
    PP = ADJ1[0:4019, 0:4019]
    PP = torch.from_numpy(PP).type(torch.FloatTensor)

    #PP = F.normalize(PP, dim=1, p=2)
    #拓扑攻击
    # ADJ = scipy.sparse.load_npz(r'D:\home\HarmoHGCL\DATASET\ACM\0.5\adjM.npz').A
    # # PPP=PP - torch.diag_embed(torch.diag(PP))
    # # PPP = torch.mm(PPP, PPP.T)
    # # PPP = F.normalize(PPP, dim=1, p=2)  # 2范数按行归一化
    # ADJ = ADJ[:4019, 4019:]
    # ADJ = torch.FloatTensor(ADJ)
    # ADJ = F.normalize(ADJ, dim=1, p=2)
    #
    # PP = scipy.sparse.load_npz(r'D:\home\HarmoHGCL\DATASET\ACM\0.4\PP.npz').A
    # PP = torch.from_numpy(PP).type(torch.FloatTensor)
    PP = F.normalize(PP, dim=1, p=2)
    PAPAP = torch.mm(PAP, PAP.T)
    PSPSP = torch.mm(PSP, PSP.T)
    # PAP = scipy.sparse.load_npz(r'D:\home\HarmoHGCL\DATASET\ACM\0.4\PAP.npz').A
    # PAP = torch.from_numpy(PAP).type(torch.FloatTensor)
    # PAP = PAP - torch.diag_embed(torch.diag(PAP))  # 去自环
    # PAP = F.normalize(PAP, dim=1, p=2)  # 2范数按行归一化
    #
    # PSP = scipy.sparse.load_npz(r'D:\home\HarmoHGCL\DATASET\ACM\0.4\PSP.npz').A
    # PSP = torch.from_numpy(PSP).type(torch.FloatTensor)
    # PSP = PSP - torch.diag_embed(torch.diag(PSP))  # 去自环
    # PSP = F.normalize(PSP, dim=1, p=1)
    ADJ = [PAP,PSP]  # 注意这里的图有语义强度

    return ADJ, features, labels, num_classes, train_idx, val_idx, test_idx, type_mask
def load_IMDB_data(prefix=r'.\data\IMDB'):
    features_0 = scipy.sparse.load_npz(prefix + '/features_0.npz').toarray()
    features_1 = scipy.sparse.load_npz(prefix + '/features_1.npz').toarray()
    features_2 = scipy.sparse.load_npz(prefix + '/features_2.npz').toarray()
    features_0 = torch.FloatTensor(features_0)
    features_1 = torch.FloatTensor(features_1)
    features_2 = torch.FloatTensor(features_2)
    features_0 = F.normalize(features_0, dim=1, p=2)
    features_1 = F.normalize(features_1, dim=1, p=2)
    features_2 = F.normalize(features_2, dim=1, p=2)
    features = [features_0, features_1, features_2]
    labels = np.load(prefix + '/labels.npy')
    labels = torch.LongTensor(labels)
    train_val_test_idx = np.load(prefix + '/train_val_test_idx.npz')  # 加载训练集，验证集，测试集的索引
    train_idx = train_val_test_idx['train_idx']
    val_idx = train_val_test_idx['val_idx']
    test_idx = train_val_test_idx['test_idx']
    type_mask = np.load(prefix + '/node_types.npy')
    num_classes = 3
    '''加载节点级信息'''
    ADJ = scipy.sparse.load_npz(prefix + '/adjM.npz').A
    ADJ = ADJ[:4278, 4278:]
    ADJ = torch.FloatTensor(ADJ)
    ADJ = F.normalize(ADJ, dim=1, p=1)

    '''加载元图级信息'''
    MDM = np.load(prefix + '/mdm.npy')
    MDM = torch.from_numpy(MDM).type(torch.FloatTensor)
    # MDM = MDM - torch.diag_embed(torch.diag(MDM))  # 去自环
    MDM = F.normalize(MDM, dim=1, p=2)
    MAM = np.load(prefix + '/mam.npy')
    MAM = torch.from_numpy(MAM).type(torch.FloatTensor)
    # MAM = MAM - torch.diag_embed(torch.diag(MAM))  # 去自环
    MAM = F.normalize(MAM, dim=1, p=2)
    MDMDM = torch.mm(MDM, MDM)

    MAMAM = torch.mm(MAM, MAM)
    ###########################################topo att
    # MDM = scipy.sparse.load_npz(r'D:\home\HarmoHGCL\DATASET\IMDB\0.5\mdm.npz').A
    # MDM = torch.from_numpy(MDM).type(torch.FloatTensor)
    # # MDM = MDM - torch.diag_embed(torch.diag(MDM))  # 去自环
    # MDM = F.normalize(MDM, dim=1, p=2)
    #
    # MAM = scipy.sparse.load_npz(r'D:\home\HarmoHGCL\DATASET\IMDB\0.5\mam.npz').A
    # MAM = torch.from_numpy(MAM).type(torch.FloatTensor)
    # # MAM = MAM - torch.diag_embed(torch.diag(MAM))  # 去自环
    # MAM = F.normalize(MAM, dim=1, p=2)
    ###################################################################






    MG = [MDMDM,MAM,MDM]  # 注意这里的图有语义强度
    return MG, features, labels, num_classes, train_idx, val_idx, test_idx, type_mask
def load_YELP_data(prefix=r'.\data\YELP'):
    features_0 = scipy.sparse.load_npz(prefix + '/features_0_b.npz').toarray()#a
    features_1 = scipy.sparse.load_npz(prefix + '/features_1_u.npz').toarray()#p
    features_2 =scipy.sparse.load_npz(prefix + '/features_2_s.npz').toarray()#p
    features_3 = scipy.sparse.load_npz(prefix + '/features_3_l.npz').toarray()#p
    features_0 = torch.FloatTensor(features_0)
    features_1 = torch.FloatTensor(features_1)
    features_2 = torch.FloatTensor(features_2)
    features_3 = torch.FloatTensor(features_3)
    features = [features_0, features_1, features_2, features_3]

    labels = np.load(prefix + '/labels.npy')
    labels = torch.LongTensor(labels)

    train_val_test_idx = np.load(prefix + '/train_val_test_idx.npy', allow_pickle=True)
    train_val_test_idx = train_val_test_idx.item()
    train_idx = train_val_test_idx['train_idx']
    val_idx = train_val_test_idx['val_idx']
    test_idx = train_val_test_idx['test_idx']

    num_classes = 4

    '''加载元图级信息'''
    BUB = scipy.sparse.load_npz(prefix + '/adj_bub.npz').A
    BUB = torch.from_numpy(BUB).type(torch.FloatTensor)
    # BUB = BUB - torch.diag_embed(torch.diag(BUB))  # 去自环
    BUB = F.normalize(BUB, dim=1, p=2)

    BSB = scipy.sparse.load_npz(prefix + '/adj_bsb.npz').A
    BSB = torch.from_numpy(BSB).type(torch.FloatTensor)
    # BSB = BSB - torch.diag_embed(torch.diag(BSB))  # 去自环
    BSB = F.normalize(BSB, dim=1, p=2)

    BLB = scipy.sparse.load_npz(prefix + '/adj_blb.npz').A
    BLB = torch.from_numpy(BLB).type(torch.FloatTensor)
    # BLB = BLB - torch.diag_embed(torch.diag(BLB))  # 去自环
    BLB = F.normalize(BLB, dim=1, p=2)

    ADJ =[BUB, BSB,BLB] # 注意这里的图有语义强度

    return ADJ, features, labels, num_classes, train_idx, val_idx, test_idx