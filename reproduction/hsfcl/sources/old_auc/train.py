# Revision 2026-11-26: restore the original module-removal ablations.
# No HSM uses 512-molecule random batches for contrastive learning and the full training set for classification.
# No Stage 1 uses the full training set for classification only. No ECFP retains the original graph-only head.
# The corrected Circle Loss, AMP clipping, seeded runs, graph cache and validation protocol are shared.
from experiment_support import RunConfig, seed_everything, load_data, extract_labels, precompute, hard_matrix, subset_matrix, seed_path, checkpoint_metadata, save_json
_RUN_CONFIG = RunConfig()
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
import re
from collections import Counter
import torch.cuda.amp as amp
import random
import shutil
from pathlib import Path
import torch.optim as opt
import torch as T
import os
import pandas as pd
import multiprocessing
import numpy as np
from torch_geometric.nn import GATConv
from torch.nn import Linear
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from multiprocessing import Pool
from tqdm import tqdm
import SDF_dispose
from rdkit import Chem
from rdkit import RDLogger
import test
import math, sys, traceback
import time
from torch_geometric.utils import dropout_edge
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from torch.utils.data import DataLoader
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import SDF_make
from rdkit.Chem import AllChem
from rdkit import DataStructs
import numpy as np
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def precompute_all_graphs(active_list, A, batch_size=256):
    return precompute(active_list, A, _RUN_CONFIG)

# 简单的数据保存
def save_vector_to_txt(vector, filename):
    with open(filename, 'w', encoding='utf-8') as file:
        for item in vector:
            file.write(f"{item}\n")

def extract_digits(s):
    # 把开头的所有非数字字符替换为空
    return int(re.sub(r'^\D+', '', s))

class GNN(nn.Module):
    def __init__(self, INPUT):
        super(GNN, self).__init__()
        # Building INPUT
        self.INPUT = INPUT
        # Defining base variables
        self.CHECKPOINT_DIR = self.INPUT["CHECKPOINT_DIR"]
        self.CHECKPOINT_FILE = os.path.join(self.CHECKPOINT_DIR, self.INPUT["NAME"])
        self.SIZE_LAYERS = self.INPUT["SIZE_LAYERS"]
        self.initial_conv = GATConv(self.SIZE_LAYERS[0], self.SIZE_LAYERS[1])
        self.conv1 = GATConv(self.SIZE_LAYERS[1], self.SIZE_LAYERS[2])
        self.conv2 = GATConv(self.SIZE_LAYERS[2], self.SIZE_LAYERS[2])
        self.linear = Linear(self.SIZE_LAYERS[2], self.SIZE_LAYERS[3])
        self.optimizer = opt.Adam(self.parameters(), lr=self.INPUT["LR"])
        self.criterion = nn.MSELoss()

    # def forward(self, x, edge_index):  # forward propagation includes defining layers
    #     out = F.relu(self.initial_conv(x, edge_index=edge_index))
    #     out = F.relu(self.conv1(out, edge_index=edge_index))
    #     out = F.relu(self.conv2(out, edge_index=edge_index))
    #     return self.linear(out)
    def forward(self, x, edge_index, drop_rate=0.0):  
        # 如果 drop_rate 大于 0 且模型处于训练模式，则随机丢弃边（图扰动）
        if drop_rate > 0.0 and self.training:
            edge_index, _ = dropout_edge(edge_index, p=drop_rate,force_undirected=True)
            # 2. 原子掩蔽 (Node Masking)：随机遮住 15% 的原子
            num_nodes = x.size(0)
            mask_indices = torch.rand(num_nodes, device=x.device) < drop_rate
            
            # 必须使用 clone()，防止在原地修改覆盖了原始数据
            x = x.clone()
        out = F.relu(self.initial_conv(x, edge_index=edge_index))
        out = F.relu(self.conv1(out, edge_index=edge_index))
        out = F.relu(self.conv2(out, edge_index=edge_index))
        return self.linear(out)

    def save_checkpoint(self):
        print(f'保存模型到 {self.CHECKPOINT_FILE}...')
        T.save(self.state_dict(), self.CHECKPOINT_FILE)

    def load_checkpoint(self):
        print(f'从 {self.CHECKPOINT_FILE} 加载模型...')
        self.load_state_dict(T.load(self.CHECKPOINT_FILE))

# 分类器网络
class ClassifierNetwork(nn.Module):
    def __init__(self, gnn_dim=32, ecfp_dim=2048, num_classes=2):
        super(ClassifierNetwork, self).__init__()
        
        # 塔 A：ECFP 指纹专属降维通道
        # 负责将 2048 维的宏观特征浓缩为 128 维的高级稠密特征
        self.ecfp_branch = nn.Sequential(
            nn.Linear(ecfp_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # 融合后的总维度：图结构特征 (32) + 浓缩指纹特征 (128) = 160
        fusion_dim = gnn_dim + 64
        
        # 融合决策塔：接收 160 维的联合特征进行最终分类
        self.final_classifier = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(32, num_classes)
        )
        
    def forward(self, gnn_emb, ecfp_emb):
        # 1. 指纹特征通过专属网络降维
        ecfp_features = self.ecfp_branch(ecfp_emb)
        
        # 2. 将 GNN 特征与降维后的指纹特征拼接 (维度: 32 + 128 = 160)
        combined_features = torch.cat([gnn_emb, ecfp_features], dim=1)
        
        # 3. 输出分类预测
        return self.final_classifier(combined_features)
class GraphOnlyClassifier(nn.Module):
    def __init__(self,gnn_dim=32,ecfp_dim=2048,num_classes=2):
        super().__init__()
        self.final_classifier=nn.Sequential(nn.Linear(gnn_dim,64),nn.BatchNorm1d(64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.BatchNorm1d(32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,num_classes))
    def forward(self,gnn_emb,ecfp_emb):
        return self.final_classifier(gnn_emb)

#==================================================
class FixedBatchCircleLoss(nn.Module):
    def __init__(self, margin=0.25, gamma=64):  # 降低gamma值
        """
        修正的批量Circle Loss
        """
        super(FixedBatchCircleLoss, self).__init__()
        self.margin = margin
        self.gamma = gamma  # 从256降到64，避免数值爆炸
        self.O_p = 1 + margin
        self.O_n = -margin
        self.delta_p = 1 - margin
        self.delta_n = margin
        
    def forward(self, anchors, positives_list, negatives_list):
        """
        修正的批量计算Circle Loss
        """
        batch_size = anchors.size(0)
        if batch_size and all(p.size(0)==positives_list[0].size(0) and p.size(0)>0 for p in positives_list) and all(q.size(0)==negatives_list[0].size(0) and q.size(0)>0 for q in negatives_list):
            a = F.normalize(anchors.float(), p=2, dim=-1)
            p = F.normalize(torch.stack(positives_list).float(), p=2, dim=-1)
            q = F.normalize(torch.stack(negatives_list).float(), p=2, dim=-1)
            sp = (a[:,None,:]*p).sum(-1).clamp(-1+1e-7,1-1e-7)
            sn = (a[:,None,:]*q).sum(-1).clamp(-1+1e-7,1-1e-7)
            ap = (self.O_p-sp.detach()).clamp(min=0)
            an = (sn.detach()-self.O_n).clamp(min=0)
            lp = -self.gamma*ap*(self.delta_p-sp)
            ln = self.gamma*an*(sn-self.delta_n)
            return F.softplus(torch.logsumexp(lp,dim=1)+torch.logsumexp(ln,dim=1)).mean()
        total_loss = anchors.float().sum() * 0.0
        valid_count = 0
        
        for i in range(batch_size):
            anchor = anchors[i].unsqueeze(0)  # [1, embed_dim]
            positives = positives_list[i]     # [num_pos, embed_dim]
            negatives = negatives_list[i]     # [num_neg, embed_dim]
            
            if positives.size(0) == 0 or negatives.size(0) == 0:
                continue
                
            # 1. 计算余弦相似度（确保数值稳定）
            anchor_norm = F.normalize(anchor.float(), p=2, dim=1)
            positives_norm = F.normalize(positives.float(), p=2, dim=1)
            negatives_norm = F.normalize(negatives.float(), p=2, dim=1)
            
            # 使用更稳定的矩阵乘法
            s_p = torch.mm(anchor_norm, positives_norm.t()).squeeze(0)  # [num_pos]
            s_n = torch.mm(anchor_norm, negatives_norm.t()).squeeze(0)  # [num_neg]
            
            # 2. 数值稳定性处理
            s_p = torch.clamp(s_p, -1.0 + 1e-7, 1.0 - 1e-7)
            s_n = torch.clamp(s_n, -1.0 + 1e-7, 1.0 - 1e-7)
            
            # 3. 计算自适应权重
            with torch.no_grad():
                alpha_p = torch.clamp(self.O_p - s_p, min=0)  # [num_pos]
                alpha_n = torch.clamp(s_n - self.O_n, min=0)  # [num_neg]
            
            # 4. 计算差距项
            delta_s_p = self.delta_p - s_p  # 正样本差距
            delta_s_n = s_n - self.delta_n  # 负样本差距
            
            # 5. 加权logits（使用更稳定的计算）
            logit_p = -self.gamma * alpha_p * delta_s_p  # = gamma * alpha_p * (s_p - delta_p)
            logit_n = self.gamma * alpha_n * delta_s_n   # [num_neg]
            
            # 6. 稳定化的损失计算
            # 分别计算正负样本的logsumexp
            logsumexp_p = torch.logsumexp(logit_p, dim=0)
            logsumexp_n = torch.logsumexp(logit_n, dim=0)
            
            # 最终损失
            loss = F.softplus(logsumexp_n + logsumexp_p)
            
            total_loss += loss
            valid_count += 1
        
        return total_loss / max(valid_count, 1)
#==================================================

def count_sdf_molecules_accurate(sdf_file):
    supplier = Chem.SDMolSupplier(sdf_file)
    valid_count = 0
    for mol in supplier:
        if mol is not None:  # 仅统计有效分子
            valid_count += 1
    return valid_count

def extract_active_property(sdf_file):
    return extract_labels(str(sdf_file).removesuffix('.sdf'), _RUN_CONFIG)

#==================================================
def load_and_validate_gesim_csv(csv_path, expected_rows, expected_cols):
    """
    加载并验证GESim CSV文件
    """
    try:
        df = pd.read_csv(csv_path, index_col=0)
        
        # 验证维度
        if df.shape[0] != expected_rows or df.shape[1] != expected_cols:
            print(f"CSV维度不匹配: 期望({expected_rows}, {expected_cols}), 实际{df.shape}")
            return None
            
        # 验证数值范围
        if df.min().min() < 0 or df.max().max() > 1:
            print("CSV包含超出[0,1]范围的相似度值")
            return None
            
        print(f"成功加载GESim CSV: {csv_path}, 形状: {df.shape}")
        return df
        
    except Exception as e:
        print(f"加载GESim CSV失败: {e}")
        return None

def get_gesim_hard_samples(gesim_df, anchor_idx, candidate_indices, k, device):
    """
    从GESim CSV中获取困难样本
    """
    if anchor_idx not in gesim_df.index:
        return []
    
    # 获取相似度分数
    similarities = []
    for idx in candidate_indices:
        if str(idx) in gesim_df.columns:
            sim = gesim_df.loc[anchor_idx, str(idx)]
            similarities.append((idx, sim))
    
    # 按相似度排序并选择前k个
    similarities.sort(key=lambda x: x[1], reverse=True)
    selected = [idx for idx, sim in similarities[:k]]
    
    return selected
#==================================================
# def evaluate_test_accuracy_fixed(encoder, classifier, test_active_values, test_file_path, device):
#     """修正的测试集准确率评估函数"""
#     encoder.eval()
#     classifier.eval()
    
#     correct = 0
#     total = 0
    
#     with torch.no_grad():
#         # 预加载所有测试分子的图数据
#         all_test_indices = list(range(len(test_active_values)))
#         all_graphs, valid_indices, _ = precompute_all_graphs(all_test_indices, test_file_path)
        
#         if len(all_graphs) == 0:
#             print("无法获取测试分子图数据")
#             return 0.0
        
#         # 批量处理所有测试分子
#         batch = Batch.from_data_list(all_graphs).to(device)
        
#         # 通过GNN编码器
#         h = encoder(batch.x, batch.edge_index)
#         g = global_mean_pool(h, batch.batch)
        
#         # 通过分类器
#         out = classifier(g)
#         _, predicted = torch.max(out.data, 1)
        
#         # 计算准确率
#         for i, mol_idx in enumerate(valid_indices):
#             if mol_idx < len(test_active_values):
#                 predicted_label = str(predicted[i].item())
#                 true_label = test_active_values[mol_idx]
                
#                 total += 1
#                 if predicted_label == true_label:
#                     correct += 1
    
#     accuracy = 100 * correct / total if total > 0 else 0
    
#     print(f"测试集总分子数: {len(test_active_values)}")
#     print(f"成功预测分子数: {total}")
#     print(f"预测正确数: {correct}")
#     print(f"预测准确率: {accuracy:.2f}%")
    
#     return accuracy
#======================================================================================
def evaluate_test_accuracy_fixed(test_graphs_cache, test_valid_cache, encoder, classifier, test_active_values, test_file_path, device, batch_size=256, verbose=False):
    """
    分批评估测试集准确率和 AUC（避免一次性把整个 test set 放到 GPU）。
    batch_size: 每次送到 GPU 的分子数（根据显存调小或调大）。
    """
    import gc
    from sklearn.metrics import roc_auc_score
    import torch.nn.functional as F
    
    encoder.eval()
    classifier.eval()

    correct = 0
    total = 0
    
    # 用于计算 AUC 的列表
    all_trues = []
    all_probs = []

    # 1) 先得到所有测试索引与对应的图（图保存在 CPU 或依据 precompute_all_graphs 实现）
    all_test_indices = list(range(len(test_active_values)))
    
    if len(test_graphs_cache) == 0:
        print("无法获取测试分子图数据")
        raise ValueError("No valid validation graphs")

    # 2) 按 batch_size 分块评估，每块只在 GPU 上存在短时间
    with torch.no_grad():
        for start in range(0, len(test_graphs_cache), batch_size):
            end = min(start + batch_size, len(test_graphs_cache))
            sub_graphs = test_graphs_cache[start:end]

            # 确保 sub_graphs 的张量在 CPU，Batch.from_data_list 会做统一搬运
            batch = Batch.from_data_list(sub_graphs).to(device)

            # encoder 前向并池化
            # 注意：如果之后你在 GNN 里加了 drop_rate，这里需要加上 drop_rate=0.0
            h = encoder(batch.x, batch.edge_index)
            gnn_embeddings = global_mean_pool(h, batch.batch)    # [B, 32]

            # ================= 新增：提取测试集的指纹特征 =================
            ecfp_embeddings = batch.ecfp.view(-1, 2048)          # [B, 2048]
            # ==============================================================

            # 2. classifier 双塔前向预测
            out = classifier(gnn_embeddings, ecfp_embeddings)    # [B, num_classes]
            
            _, predicted = torch.max(out.data, 1)
            predicted = predicted.cpu()              # 立刻回 CPU
            
            # 核心：获取预测为 1 (Active) 的概率，用于计算 AUC
            probs = F.softmax(out, dim=1)[:, 1].cpu().numpy()

            # labels：batch 中的分子对应 global valid_indices[start:end]
            for i_local, global_idx in enumerate(test_valid_cache[start:end]):
                if global_idx < len(test_active_values):
                    true_label_str = test_active_values[global_idx]
                    pred_label_str = str(predicted[i_local].item())
                    
                    total += 1
                    if pred_label_str == true_label_str:
                        correct += 1
                        
                    # 为 AUC 收集真实标签 (转为 int) 和 概率
                    all_trues.append(int(true_label_str))
                    all_probs.append(probs[i_local])

            # 释放本 batch 的大对象并清理显存
            del batch, h, gnn_embeddings, ecfp_embeddings, out, predicted
            # Reuse allocator blocks between validation batches.

            if verbose:
                print(f"Evaluated {min(end, len(test_graphs_cache))}/{len(test_graphs_cache)} test graphs. current acc = {100*correct/total if total>0 else 0:.2f}%")

    # 计算最终准确率
    accuracy = 100 * correct / total if total > 0 else 0.0
    
    try:
        # 使用 sklearn 计算 ROC-AUC
        auc_score = roc_auc_score(all_trues, all_probs)
    except ValueError as exc:
        raise ValueError("Invalid validation labels/probabilities; cannot compute ROC-AUC") from exc
    if not np.isfinite(auc_score):
        raise ValueError("Validation ROC-AUC is not finite")

    print(f"测试集总分子数: {len(test_active_values)}")
    print(f"成功预测分子数: {total}")
    print(f"预测正确数: {correct}")
    print(f"预测准确率: {accuracy:.2f}%")
    print(f"测试集 ROC-AUC: {auc_score:.4f}")
    
    # 同时返回 accuracy 和 auc_score
    return accuracy, auc_score

#======================================================================================
# 绘制并保存训练进度图表的函数
def plot_training_progress(contrastive_losses, classification_losses, train_accuracies, test_accuracies, total_epochs, A,final_model_path):
    plt.figure(figsize=(20, 5))
    
    # 绘制对比学习损失
    plt.subplot(1, 4, 1)
    plt.plot(range(total_epochs), contrastive_losses, label="Contrastive Loss", color="purple", marker="^")
    plt.title("Contrastive Learning Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    # 绘制分类损失
    plt.subplot(1, 4, 2)
    plt.plot(range(total_epochs), classification_losses, label="Classification Loss", color="red", marker="^")
    plt.title("Classification Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    # 绘制训练准确率
    plt.subplot(1, 4, 3)
    plt.plot(range(total_epochs), train_accuracies, label="Train Accuracy", color="blue", marker="o")
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    
    # 绘制测试准确率
    plt.subplot(1, 4, 4)
    plt.plot(range(total_epochs), test_accuracies, label="Test Accuracy", color="green", marker="s")
    plt.axhline(y=85, color='r', linestyle='--', label='Early Stop Threshold (85%)')
    plt.title("Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    final_model_path = final_model_path.replace('.pth',".jpg")
    plt.tight_layout()
    plt.savefig(final_model_path, dpi=300)
    plt.show()
    print('图像完成',final_model_path)
#===================================================================================
def matrixmake(active_1_name, active_0_name, number_matrix, Matrix, graph_matrix, A, n, similer_nuber, cycle=0):
    return subset_matrix(A, Matrix, n, similer_nuber, _RUN_CONFIG, cycle)
#===================================================================================
def unwrap_state_dict(module):
    """
    如果 module 被包装（如 torch.compile 生成的 wrapper），尝试取 module._orig_mod.state_dict()
    否则返回 module.state_dict()
    """
    try:
        # torch.compile 等可能把原模块放在 _orig_mod 属性下
        orig = getattr(module, "_orig_mod", None)
        if orig is not None:
            return orig.state_dict()
    except Exception:
        pass
    # fallback
    return module.state_dict()

def number_to_label(num):
            """
            把 number -> label 的逻辑放这里。
            情形 A: 如果 active_1_name 是 active 分类的 name 列表（例如包含 'name4'），
                    则用 'num in active_1_name' 判定 label。
            情形 B: 如果你在别处有 number->label 的映射表（例如 number_label_map），
                    请把下面的判断替换为 number_label_map[num]。
            """
            # 假设 number 是形如 'name4' 或 '4' 的字符串/数字
            key = 'name'+str(num)
            # 优先检查你已有的 active_1_name（假设它是 active 类名字的集合/列表）
            if key in active_1_name:
                return 1
            # 否则默认 0 （如有更精确的映射请替换此处）
            elif key in active_0_name:
                return 0
            else:
                raise ValueError("类别值无效")

def random_batch_contrastive_loss(embeddings, labels, loss_function):
    """Each eligible molecule contrasts with all same/opposite labels in its batch."""
    positions = [[i for i, label in enumerate(labels) if label == y] for y in (0, 1)]
    if not all(positions):
        return None, 0

    groups = [embeddings[torch.as_tensor(indices, device=embeddings.device)] for indices in positions]
    total_loss = 0.0
    anchor_count = 0
    for anchors, negatives in (groups, groups[::-1]):
        count = len(anchors)
        if count < 2:
            continue
        # Equal-size pairs within each label allow the existing batched loss.
        other_positions = ~torch.eye(count, dtype=torch.bool, device=embeddings.device)
        positives = anchors.expand(count, -1, -1)[other_positions].reshape(count, count - 1, -1)
        total_loss = total_loss + count * loss_function(anchors, list(positives.unbind()), [negatives] * count)
        anchor_count += count
    return (total_loss / anchor_count, anchor_count) if anchor_count else (None, 0)


def TRAIN(A,n,similer_nuber,bili,sim_baifenbi,randon_baifenbi,savepth,run_config=None):
    global _RUN_CONFIG
    _RUN_CONFIG = run_config or RunConfig()
    cfg = _RUN_CONFIG
    seed_everything(cfg)
    savepth = seed_path(savepth, cfg)
    anchor_rng = np.random.default_rng(cfg.seed + 17)
    started_at = time.time()
    best_epoch = 0
    epoch_records = []
    # n为随机个数，similer_nuber为相似个数
    jieyue=0
    scaler = torch.amp.GradScaler('cuda', enabled=(cfg.device != 'cpu' and torch.cuda.is_available()))
    # MAX_GRAPH_PER_BATCH = 2000
    # 关闭RDKit的警告信息
    RDLogger.DisableLog('rdApp.*')
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    active_values, active_0_name, active_1_name = extract_active_property(A+".sdf")
    train_data = load_data(A, cfg)
    if not active_0_name or not active_1_name:
        raise ValueError('Training requires both classes')
    if not cfg.uses_hsm:
        n = similer_nuber = 0
    elif n < 0 or similer_nuber < 0 or n + similer_nuber < 1 or n + similer_nuber > min(len(active_0_name), len(active_1_name)-1):
        raise ValueError('Requested subset exceeds non-anchor class pool')
    # 加载测试集数据
    dataset_name = Path(A).name.removeprefix(''.join(map(str,bili)))
    if dataset_name == 'BBBP': raise ValueError('Use ABBBP consistently')
    test_file_path = str(Path(A).parent.parent / 'validation' / dataset_name)

    test_active_values, test_active_0_name, test_active_1_name = extract_active_property(test_file_path+ ".sdf")
    
    # 设备配置
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg.device=='auto' else cfg.device)
    print(f'使用设备是{device}')
    
    graph_cache = train_data['graphs']
    labels = train_data['labels']
    if cfg.uses_hsm:
        hard_samples = hard_matrix(A, similer_nuber, cfg)
        print('相似矩阵生成完成')
    elif cfg.variant == 'no_hsm':
        # Match the original Random-CL pool and use a separate seeded shuffle.
        full_ids = [extract_digits(name) for name in active_1_name + active_0_name]
        shuffle_generator = torch.Generator().manual_seed(cfg.seed + 31)
    else:
        full_ids = [extract_digits(name) for name in active_0_name + active_1_name]
        classification_rng = random.Random(cfg.seed + 31)

    # 超参数
    # ========== 训练节奏 / 调度超参（你要求的 4 段节奏在这里配置） ==========
    total_epochs = cfg.epochs          # 最大训练轮数（不超过400）
    # 图扰动（edge/node dropout）调度
    perturb_start = 100         # 从哪个 epoch 开始引入扰动（包含）
    perturb_ramp_end = 150      # 在哪一轮结束线性增加（150 之前为 ramp）
    target_drop_rate = 0.25     # 目标扰动强度（建议初始试 0.05~0.2）
    # 第二阶段（classification）调度
    second_phase_start = 0    # >=200 开启第二阶段（分类微调）
    second_phase_enhance_start  = 200
    second_phase_enhance_end = 300  # 在 200-299 做增强行为
    # 早停（仅在 >300 时生效）
    early_stop_epoch_start = cfg.early_stop_start  # 在哪一轮之后才启用早停判定（你的要求：大于300后）
    early_stop_patience = cfg.patience      # 早停耐心（可调）
    # =======================================================================
    lr = 1e-3  # 学习率
    temperature = 0.05  # 对比学习温度参数
    all_reduce_molecule_numbers = []

    # 早停参数
    early_stop_threshold = 0.90  # 测试准确率阈值
    patience = cfg.patience  # shared patience
    best_test_acc = float('-inf')
    patience_counter = 0
    
    # 性能指标跟踪变量
    contrastive_losses = []  # 对比学习损失历史
    classification_losses = []  # 分类损失历史
    train_accuracies = []  # 训练准确率历史
    test_accuracies = []  # 测试准确率历史

    # 获取特征维度
    num_node_features = next(iter(graph_cache.values())).x.size(1)
    # 创建GNN编码器
    print("创建GNN编码器...")
    hidden_dim1 = 64
    hidden_dim2 = 64
    encoder_output_dim = 32
    
    gnn_input = {
        "LR": lr,
        "NAME": "GNN_Encoder",
        "CHECKPOINT_DIR": "",
        "SIZE_LAYERS": [num_node_features, hidden_dim1, hidden_dim2, encoder_output_dim]
    }
    
    encoder = GNN(gnn_input).to(device)
    print("GNN编码器创建成功（未编译）")
    
    # 定义分类器
    classifier_cls = GraphOnlyClassifier if cfg.variant=='no_ecfp' else ClassifierNetwork
    classifier = classifier_cls(gnn_dim=encoder_output_dim, ecfp_dim=2048, num_classes=2).to(device)    
    contrastive_optimizer = optim.AdamW(encoder.parameters(), lr=cfg.encoder_lr, weight_decay=1e-5)
    classification_optimizer = optim.AdamW(classifier.parameters(), lr=cfg.classifier_lr, weight_decay=1e-5)
    #=========================================================================
    w0 = (len(active_0_name)+len(active_1_name)) / (2 * len(active_0_name))
    w1 = (len(active_0_name)+len(active_1_name)) / (2 * len(active_1_name))

    # 可选：限制权重上界，避免过大
    max_weight = 10.0
    w0 = min(w0, max_weight)
    w1 = min(w1, max_weight)
    class_weights_tensor = torch.tensor([w0, w1], dtype=torch.float, device=device)

    # 最终 criterion：CrossEntropyLoss 支持 weight 参数
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    # 打印以便调试／记录
    # print(f"Class counts (train): {class_counts}, class_weights: {class_weights}")
    #=========================================================================
    
    # 学习率调度器
    contrastive_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        contrastive_optimizer, T_max=total_epochs, eta_min=1e-5
    )
    classification_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        classification_optimizer, T_max=total_epochs, eta_min=1e-6
    )
    # ================= 新增：预加载测试集 =================
    
    t_start = time.time()
    all_test_indices = list(range(len(test_active_values)))
    # 调用 precompute_all_graphs 一次性读入内存
    test_graphs_cache, test_valid_cache, _ = precompute_all_graphs(all_test_indices, test_file_path)
    # ====================================================
    # ================= 统计模型可训练参数量 =================
    # encoder_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    # classifier_params = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    # total_trainable_params = encoder_params + classifier_params
    
    # print("\n" + "="*40)
    # print(f"📊 模型参数量统计:")
    # print(f"  - GNN 编码器参数量: {encoder_params:,}")
    # print(f"  - 多模态分类器参数量: {classifier_params:,}")
    # print(f"  - 总可训练参数量: {total_trainable_params:,}")
    # print("="*40 + "\n")
    # ========================================================
    print("开始训练...")
    
    for epoch in range(total_epochs):

        if epoch == 0:
            epochtime=time.time()
        else:
            print(time.time()-epochtime)
            epochtime=time.time()
        # --- 计算当前 epoch 的图扰动强度（严格按你的节奏）
        if epoch < perturb_start:
            current_drop_rate = 0.0
        elif perturb_start <= epoch < perturb_ramp_end:
            frac = (epoch - perturb_start) / max(1, (perturb_ramp_end - perturb_start))
            current_drop_rate = frac * target_drop_rate
        else:
            current_drop_rate = target_drop_rate
        print(f'Epoch: {epoch+1}/{total_epochs}')
        encoder.train()
        classifier.eval()
        if cfg.uses_hsm:
            if epoch % 40 == 0:
                subset_ids, _, _, _ = subset_matrix(
                    A, hard_samples, n, similer_nuber, cfg, cycle=epoch // 40
                )
            total_rows = len(subset_ids)
            if 700 < total_rows < 1000:
                rows_this_epoch = subset_ids[anchor_rng.choice(total_rows, 600, replace=False)]
            elif total_rows > 1000:
                rows_this_epoch = subset_ids[anchor_rng.choice(total_rows, 300, replace=False)]
            else:
                rows_this_epoch = subset_ids
            cls_ids = list(dict.fromkeys(rows_this_epoch.ravel().tolist()))
            random.Random(cfg.seed + epoch + 31).shuffle(cls_ids)
            contrastive_rows = len(rows_this_epoch)
            batch_size = cfg.anchor_batch_size
        elif cfg.variant == 'no_hsm':
            # Original Random-CL: random batches of 512 over the entire training set.
            order = torch.randperm(len(full_ids), generator=shuffle_generator).tolist()
            cls_ids = [full_ids[i] for i in order]
            contrastive_rows = len(cls_ids)
            batch_size = 512
        else:
            # No Stage 1: direct supervised training on the entire training set.
            classification_rng.shuffle(full_ids)
            cls_ids = full_ids
            contrastive_rows = 0
            batch_size = cfg.anchor_batch_size

        begin_time = time.time()
        if epoch < 100:
            print("无数据增强")

        batch_circle_loss = FixedBatchCircleLoss(margin=0.25, gamma=64).to(device)
        contrastive_epoch_sum = 0.0
        contrastive_epoch_count = 0
        if contrastive_rows:
            print("  进行行级批量Circle Loss对比学习...")

        for batch_start in tqdm(range(0, contrastive_rows, batch_size)):
            batch_end = min(batch_start + batch_size, contrastive_rows)
            if cfg.uses_hsm:
                rows = rows_this_epoch[batch_start:batch_end]
                unique_ids, inverse = np.unique(rows, return_inverse=True)
                pooled_chunks = []
                for start in range(0, len(unique_ids), cfg.encoder_chunk_size):
                    chunk_ids = unique_ids[start:start + cfg.encoder_chunk_size]
                    batch_data = Batch.from_data_list([graph_cache[int(i)] for i in chunk_ids]).to(device)
                    with torch.amp.autocast(device.type, enabled=device.type == 'cuda'):
                        h = encoder(batch_data.x, batch_data.edge_index, drop_rate=current_drop_rate)
                        pooled_chunks.append(global_mean_pool(h, batch_data.batch))
                embeddings = torch.cat(pooled_chunks, dim=0)
                lookup = torch.as_tensor(inverse.reshape(rows.shape), device=device, dtype=torch.long)
                row_embeddings = embeddings[lookup]
                class_size = n + similer_nuber
                anchor_count = len(rows)
                with torch.amp.autocast(device.type, enabled=False):
                    batch_loss = batch_circle_loss(
                        row_embeddings[:, -1],
                        list(row_embeddings[:, class_size:2 * class_size].unbind()),
                        list(row_embeddings[:, :class_size].unbind()),
                    )
            else:
                ids = cls_ids[batch_start:batch_end]
                batch_data = Batch.from_data_list([graph_cache[i] for i in ids]).to(device)
                with torch.amp.autocast(device.type, enabled=device.type == 'cuda'):
                    h = encoder(batch_data.x, batch_data.edge_index, drop_rate=current_drop_rate)
                    embeddings = global_mean_pool(h, batch_data.batch)
                with torch.amp.autocast(device.type, enabled=False):
                    batch_loss, anchor_count = random_batch_contrastive_loss(
                        embeddings, [labels[i] for i in ids], batch_circle_loss
                    )
                if not anchor_count:
                    continue

            contrastive_optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(batch_loss):
                raise FloatingPointError('Nonfinite contrastive loss')
            scaler.scale(batch_loss).backward()
            scaler.unscale_(contrastive_optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
            scaler.step(contrastive_optimizer)
            scaler.update()
            contrastive_epoch_sum += batch_loss.item() * anchor_count
            contrastive_epoch_count += anchor_count

        contrastive_loss = torch.tensor(
            contrastive_epoch_sum / max(contrastive_epoch_count, 1), device=device
        )
        print(f"第一阶段结束{time.time()-begin_time}第二阶段")
        if epoch >= second_phase_start:
            print("第二阶段")
            encoder.train()
            classifier.train()
            train_cls_graphs = [graph_cache[i] for i in cls_ids]
            train_cls_labels = [labels[i] for i in cls_ids]

            classification_loss_total = 0.0
            classification_batches = 0
            correct_predictions = 0
            total_predictions = 0
            
            # 设置 Batch Size 控制显存
            cls_batch_size = cfg.cls_batch_size  

            # 实时前向与反向传播 (取代了原来提前把 embedding 存进字典的耗显存做法)
            for i in range(0, len(train_cls_graphs), cls_batch_size):
                batch_graphs = train_cls_graphs[i : i+cls_batch_size]
                if len(batch_graphs) < 2:
                    continue
                batch_labels = torch.tensor(train_cls_labels[i : i+cls_batch_size], dtype=torch.long, device=device)
                
                batch_data = Batch.from_data_list(batch_graphs).to(device)
                
                classification_optimizer.zero_grad(set_to_none=True)
                contrastive_optimizer.zero_grad(set_to_none=True)
                
                with torch.amp.autocast(device.type, enabled=device.type=='cuda'):
                    # 1. GNN 提取图结构局部特征 (保持不变)
                    h = encoder(batch_data.x, batch_data.edge_index, drop_rate=current_drop_rate)
                    gnn_embeddings = global_mean_pool(h, batch_data.batch)
                    
                    # ================= 新增：指纹特征提取 =================
                    # 从 PyG 的 Batch 背包中取出自动拼接好的 2048 维指纹
                    # 使用 view(-1, 2048) 确保维度绝对安全，不受单样本影响
                    ecfp_embeddings = batch_data.ecfp.view(-1, 2048)
                    # =======================================================
                    
                    # 2. 关键：同时将两股特征送入双塔分类器！
                    classifier_out = classifier(gnn_embeddings, ecfp_embeddings)
                    
                    # 3. 计算交叉熵损失
                    loss = criterion(classifier_out, batch_labels)
                    
                scaler.scale(loss).backward()
                
                # 关键：同时更新两个网络的参数
                scaler.step(classification_optimizer)
                scaler.step(contrastive_optimizer)
                scaler.update()
                
                classification_loss_total += loss.item()
                classification_batches += 1
                _, predicted = torch.max(classifier_out.data, 1)
                total_predictions += batch_labels.size(0)
                correct_predictions += (predicted == batch_labels).sum().item()

            # 计算本 Epoch 的平均指标
            classification_loss = classification_loss_total / max(classification_batches, 1)
            train_accuracy = 100 * correct_predictions / total_predictions if total_predictions > 0 else 0.0

            # 6) 评估测试集准确率（保留你原来的评估函数）
            test_accuracy,test_auc = evaluate_test_accuracy_fixed(test_graphs_cache, test_valid_cache,encoder, classifier, test_active_values, test_file_path, device)
            # 4. 记录指标
            contrastive_losses.append(contrastive_loss.item())
            classification_losses.append(classification_loss)
            train_accuracies.append(train_accuracy)
            test_accuracies.append(test_accuracy)
            
            
            contrastive_scheduler.step()
            classification_scheduler.step()

        
            print(f"Epoch [{epoch + 1}/{total_epochs}]:")
            print(f"  对比损失: {contrastive_loss.item():.4f}")
            print(f"  分类损失: {classification_loss:.4f}")
            print(f"  训练准确率: {train_accuracy:.2f}%")
            print(f"  测试准确率: {test_accuracy:.2f}%")
            if torch.isnan(contrastive_loss) or torch.isinf(contrastive_loss):
                print("警告：对比损失出现NaN或Inf！")
                break
            # 6. 早停检查
            if test_auc > best_test_acc:
                best_test_acc = test_auc
                patience_counter = 0
                best_epoch = epoch+1
                # 保存最佳模型
                best_model_path = savepth
                torch.save({
                            'encoder_state_dict': unwrap_state_dict(encoder),
                            'classifier_state_dict': unwrap_state_dict(classifier),
                            'epoch': epoch,
                            'test_accuracy': test_accuracy,
                            **checkpoint_metadata(cfg,A,test_file_path,epoch,test_auc)
                        }, best_model_path)
                print(f"  新的最佳模型已保存，测试准确率: {best_test_acc:.2f}%")
            else:
                patience_counter += 1
                print(f"  早停计数器: {patience_counter}/{patience}")
                
        epoch_records.append({'epoch':epoch+1,'validation_auc':float(test_auc),'validation_accuracy':float(test_accuracy)/100,'contrastive_loss':float(contrastive_loss.item()),'classification_loss':float(classification_loss),'seconds':time.time()-epochtime})
        save_json(str(Path(savepth).with_suffix('.history.json')), epoch_records)
        if epoch >= early_stop_epoch_start and patience_counter >= early_stop_patience:
            print('Validation early stopping')
            break

    print("训练完成！")
    print(f"最佳测试准确率: {best_test_acc:.2f}%")
    
    # 保存最终模型
    final_model_path = best_model_path
    
    print(f"最终模型已保存到{final_model_path}")
    
    # 绘制训练进度
    plot_training_progress(contrastive_losses, classification_losses, train_accuracies, test_accuracies, len(contrastive_losses), A, final_model_path)
    
    save_json(str(Path(savepth).with_suffix('.run.json')), {
        **checkpoint_metadata(cfg,A,test_file_path,best_epoch-1,best_test_acc),
        'checkpoint':str(Path(savepth).resolve()),'epochs_completed':epoch+1,
        'elapsed_seconds':time.time()-started_at,'hard_count':similer_nuber,'random_count':n,
        'valid_train_count':len(active_0_name)+len(active_1_name),
        'train_class0':len(active_0_name),'train_class1':len(active_1_name),
        'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0})
    return epoch, all_reduce_molecule_numbers, len(active_values), test_accuracy

if __name__ == '__main__':
    from experiment_runner import cli
    cli(default_variant='full')
