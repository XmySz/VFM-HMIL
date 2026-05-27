"""
骨质疏松四分类离线训练脚本
训练过程中计算并打印 AUC，保存最佳 ACC 或 AUC 对应的权重
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from feature_dataset import OfflineFeatureDataset
from mil_model import OsteoporosisMILModel

# ===================== 四分类标签体系 =====================
NUM_CLASSES = 4
LABEL_NAMES = {0: '无骨折风险', 1: '低骨折风险', 2: '高骨折风险', 3: '极高骨折风险'}


def get_args():
    parser = argparse.ArgumentParser("Osteoporosis MIL 四分类离线训练")
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--train_batch_size', type=int, default=128)
    parser.add_argument('--val_batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    return parser.parse_args()


def prepare_data(excel_path, feature_dir):
    """Split dataset into Train, Valid, Test1, Test2 based on Split column"""
    label_map = {
        '无骨折风险': 0,
        '低骨折风险': 1,
        '高骨折风险': 2,
        '极高骨折风险': 3
    }
    
    df = pd.read_excel(excel_path)
    df['住院号'] = df['住院号'].astype(str).str.replace(r'\.0$', '', regex=True)
    df['label'] = df['新标签'].map(label_map)
    df = df.dropna(subset=['label', 'Split'])
    df['label'] = df['label'].astype(int)
    
    # Find all available feature files
    available_pts = set(f.replace('.pt', '') for f in os.listdir(feature_dir) if f.endswith('.pt'))
    
    splits = {}
    
    for split_name in ['Train', 'Valid', 'Test1', 'Test2']:
        sub = df[df['Split'] == split_name]
        ids, labels = [], []
        for _, row in sub.iterrows():
            pid = str(row['住院号'])
            if pid in available_pts:
                ids.append(pid)
                labels.append(int(row['label']))
        splits[split_name] = (ids, labels)
    
    # Print dataset statistics
    from collections import Counter
    total = 0
    for sname in ['Train', 'Valid', 'Test1', 'Test2']:
        ids, labels = splits[sname]
        total += len(ids)
        counts = Counter(labels)
        print(f"[*] {sname}: 成功匹配 {len(ids)} 个特征文件")
        for c in range(NUM_CLASSES):
            print(f"    [{LABEL_NAMES[c]}] 样本数: {counts.get(c, 0)}")
    print(f"[*] 总计: {total} 个样本")
    
    return splits


def compute_per_class_acc(all_labels, all_preds):
    """计算每个类别的准确率"""
    per_class = {}
    for c in range(NUM_CLASSES):
        mask = (all_labels == c)
        if mask.sum() > 0:
            per_class[c] = (all_preds[mask] == c).sum().item() / mask.sum().item()
        else:
            per_class[c] = 0.0
    return per_class


def compute_auc(all_labels, all_probs):
    """
    计算宏平均 AUC (One-vs-Rest)
    :param all_labels: [N] 整数标签
    :param all_probs:  [N, NUM_CLASSES] softmax 概率
    """
    try:
        labels_np = all_labels.numpy()
        probs_np = all_probs.numpy()
        # 构建 one-hot 用于多分类 AUC
        onehot = np.zeros((len(labels_np), NUM_CLASSES))
        for i, l in enumerate(labels_np):
            onehot[i, l] = 1
        return roc_auc_score(onehot, probs_np, multi_class='ovr', average='macro')
    except Exception:
        return 0.0


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []
    pbar = tqdm(dataloader, desc="Training")
    for bones_dict, labels in pbar:
        for k in bones_dict.keys():
            bones_dict[k] = bones_dict[k].to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        
        logits, _ = model(bones_dict)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        
        probs = torch.softmax(logits, dim=1)
        _, predicted = torch.max(logits, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        all_preds.append(predicted.cpu())
        all_labels.append(labels.cpu())
        all_probs.append(probs.detach().cpu())
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{correct/total:.3f}"})
    
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_probs = torch.cat(all_probs)
    per_class = compute_per_class_acc(all_labels, all_preds)
    auc = compute_auc(all_labels, all_probs)
    return total_loss / total, correct / total, per_class, auc


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []
    pbar = tqdm(dataloader, desc="Validation")
    for bones_dict, labels in pbar:
        for k in bones_dict.keys():
            bones_dict[k] = bones_dict[k].to(device)
        labels = labels.to(device)
        logits, _ = model(bones_dict)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        
        probs = torch.softmax(logits, dim=1)
        _, predicted = torch.max(logits, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        all_preds.append(predicted.cpu())
        all_labels.append(labels.cpu())
        all_probs.append(probs.cpu())
    
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_probs = torch.cat(all_probs)
    per_class = compute_per_class_acc(all_labels, all_preds)
    auc = compute_auc(all_labels, all_probs)
    return total_loss / total, correct / total, per_class, auc


def main():
    args = get_args()
    excel_path = r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\All.xlsx"
    feature_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\OfflineFeatures_resnet50"

    splits = prepare_data(excel_path, feature_dir)
    
    train_imgs, train_labels = splits['Train']
    val_imgs, val_labels = splits['Valid']
    test1_imgs, test1_labels = splits['Test1']
    test2_imgs, test2_labels = splits['Test2']
    
    train_dataset = OfflineFeatureDataset(train_imgs, feature_dir, train_labels)
    val_dataset = OfflineFeatureDataset(val_imgs, feature_dir, val_labels)
    test1_dataset = OfflineFeatureDataset(test1_imgs, feature_dir, test1_labels)
    test2_dataset = OfflineFeatureDataset(test2_imgs, feature_dir, test2_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers)
    test1_loader = DataLoader(test1_dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers)
    test2_loader = DataLoader(test2_dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Initialize the 4-class MIL model (num_classes=4)
    model = OsteoporosisMILModel(
        config=None, ckpt_path=None, feature_dim=1024, num_classes=NUM_CLASSES, 
        freeze_encoder=True, offline_features=True
    ).to(device)

    # Compute class weights using smooth inverse frequency to handle class imbalance
    from collections import Counter
    train_counts = Counter(train_labels)
    n_total = len(train_labels)
    class_weights = torch.tensor(
        [np.sqrt(n_total / train_counts[c]) for c in range(NUM_CLASSES)],
        dtype=torch.float32
    ).to(device)
    print(f"[*] Class weights (smooth inverse frequency): {[f'{w:.3f}' for w in class_weights.tolist()]}")
    
    # Use label smoothing to mitigate overfitting from ambiguous boundaries
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Apply Cosine Annealing learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    best_val_acc = 0.0
    best_val_auc = 0.0
    os.makedirs("output_weights", exist_ok=True)

    # Tensorboard Logger
    writer = SummaryWriter(log_dir="runs/four_class_splitold_1")
    
    for epoch in range(args.epochs):
        print(f"\n[ Epoch {epoch+1}/{args.epochs} ]")
        
        # ---- 训练 ----
        train_loss, train_acc, train_cls, train_auc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f" => Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train AUC: {train_auc:.4f}")
        for c in range(NUM_CLASSES):
            print(f"    [{LABEL_NAMES[c]}] Train Acc: {train_cls[c]:.3f}")
        
        # ---- 验证 ----
        val_loss, val_acc, val_cls, val_auc = validate(model, val_loader, criterion, device)
        print(f" => Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | Val AUC:   {val_auc:.4f}")
        for c in range(NUM_CLASSES):
            print(f"    [{LABEL_NAMES[c]}] Val Acc:   {val_cls[c]:.3f}")
        
        # ---- 外部测试集评估 (每个 epoch 评估) ----
        for test_name, test_loader_i in [('Test1', test1_loader), ('Test2', test2_loader)]:
            t_loss, t_acc, t_cls, t_auc = validate(model, test_loader_i, criterion, device)
            print(f" => {test_name} Loss: {t_loss:.4f} | {test_name} Acc: {t_acc:.4f} | {test_name} AUC: {t_auc:.4f}")
            for c in range(NUM_CLASSES):
                print(f"    [{LABEL_NAMES[c]}] {test_name} Acc: {t_cls[c]:.3f}")
            writer.add_scalar(f'Accuracy/{test_name}', t_acc, epoch + 1)
            writer.add_scalar(f'AUC/{test_name}', t_auc, epoch + 1)
        
        # TensorBoard 打点
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Learning Rate', current_lr, epoch + 1)
        writer.add_scalar('Loss/Train', train_loss, epoch + 1)
        writer.add_scalar('Loss/Validation', val_loss, epoch + 1)
        writer.add_scalar('Accuracy/Train', train_acc, epoch + 1)
        writer.add_scalar('Accuracy/Validation', val_acc, epoch + 1)
        writer.add_scalar('AUC/Train', train_auc, epoch + 1)
        writer.add_scalar('AUC/Validation', val_auc, epoch + 1)
        
        # 记录最佳验证指标
        if val_acc > best_val_acc:
            best_val_acc = val_acc
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            
        # Checkpoint saving strategy
        save_path = f"output_weights/epoch{epoch+1}_acc{val_acc:.4f}_auc{val_auc:.4f}.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'val_acc': val_acc,
            'val_auc': val_auc,
            'epoch': epoch + 1
        }, save_path)
        print(f"   [*] 记录更新 (当前最佳 ACC={best_val_acc:.4f}, AUC={best_val_auc:.4f}), 检查点已保存 -> {save_path}")

        # Update learning rate scheduler
        scheduler.step()

    writer.close()
    print(f"\n[Done] 四分类训练完成！最佳 Val ACC={best_val_acc:.4f} | 最佳 Val AUC={best_val_auc:.4f}")

if __name__ == '__main__':
    main()
