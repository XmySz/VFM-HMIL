import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from feature_dataset import OfflineFeatureDataset
from mil_model import OsteoporosisMILModel

def get_args():
    parser = argparse.ArgumentParser("Domain Classifier: Internal vs External")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    return parser.parse_args()

def prepare_domain_data(excel_path, feature_dir):
    df = pd.read_excel(excel_path)
    df['住院号'] = df['住院号'].astype(str).str.replace(r'\.0$', '', regex=True)
    df = df.dropna(subset=['Split'])
    
    # Domain labels: 0 for Internal (Train/Valid), 1 for External (Test1/Test2)
    def determine_domain(split):
        if split in ['Train', 'Valid']:
            return 0
        elif split in ['Test1', 'Test2']:
            return 1
        return None
        
    df['domain_label'] = df['Split'].apply(determine_domain)
    df = df.dropna(subset=['domain_label'])
    df['domain_label'] = df['domain_label'].astype(int)
    
    available_pts = set(f.replace('.pt', '') for f in os.listdir(feature_dir) if f.endswith('.pt'))
    
    valid_ids, valid_labels = [], []
    for _, row in df.iterrows():
        pid = str(row['住院号'])
        if pid in available_pts:
            valid_ids.append(pid)
            valid_labels.append(row['domain_label'])
            
    print(f"[*] 成功加载 {len(valid_ids)} 个特征文件")
    from collections import Counter
    counts = Counter(valid_labels)
    print(f"    [Internal Data] 标签 0 样本数: {counts[0]}")
    print(f"    [External Data] 标签 1 样本数: {counts[1]}")
    
    # Split data into train and validation sets for domain classifier
    train_imgs, val_imgs, train_labels, val_labels = train_test_split(
        valid_ids, valid_labels, test_size=0.3, random_state=42, stratify=valid_labels
    )
    return train_imgs, val_imgs, train_labels, val_labels


def compute_auc(all_labels, all_probs):
    try:
        labels_np = all_labels.numpy()
        probs_np = all_probs.numpy()[:, 1] # 取判定为External类的概率
        return roc_auc_score(labels_np, probs_np)
    except Exception:
        return 0.0


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    all_labels = []
    all_probs = []
    
    pbar = tqdm(dataloader, desc="Training Domain Classifier", leave=False)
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
        all_labels.append(labels.cpu())
        all_probs.append(probs.detach().cpu())
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{correct/total:.3f}"})
        
    all_labels = torch.cat(all_labels)
    all_probs = torch.cat(all_probs)
    auc = compute_auc(all_labels, all_probs)
    return total_loss / total, correct / total, auc


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_labels = []
    all_probs = []
    
    for bones_dict, labels in dataloader:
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
        all_labels.append(labels.cpu())
        all_probs.append(probs.cpu())
        
    all_labels = torch.cat(all_labels)
    all_probs = torch.cat(all_probs)
    auc = compute_auc(all_labels, all_probs)
    return total_loss / total, correct / total, auc


def main():
    args = get_args()
    excel_path = r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\All.xlsx"
    feature_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\OfflineFeatures_resnet50"
    
    train_imgs, val_imgs, train_labels, val_labels = prepare_domain_data(excel_path, feature_dir)
    
    train_dataset = OfflineFeatureDataset(train_imgs, feature_dir, train_labels)
    val_dataset = OfflineFeatureDataset(val_imgs, feature_dir, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Domain classifier: 2 classes (0: Internal, 1: External)
    model = OsteoporosisMILModel(
        config=None, ckpt_path=None, feature_dim=1024, num_classes=2, 
        freeze_encoder=True, offline_features=True
    ).to(device)
    
    # 处理数据分布不平衡
    from collections import Counter
    train_counts = Counter(train_labels)
    n_total = len(train_labels)
    class_weights = torch.tensor(
        [np.sqrt(n_total / train_counts[c]) for c in range(2)],
        dtype=torch.float32
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    best_auc = 0.0
    for epoch in range(args.epochs):
        t_loss, t_acc, t_auc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc, v_auc = validate(model, val_loader, criterion, device)
        
        print(f"[Epoch {epoch+1}/{args.epochs}] Train (Loss:{t_loss:.4f} AUC:{t_auc:.4f})  =>  Val (Loss:{v_loss:.4f} Acc:{v_acc:.4f} AUC:{v_auc:.4f})")
        
        if v_auc > best_auc:
            best_auc = v_auc

    print(f"\n" + "="*50)
    print(f"域分类器最终评估结果: 最佳验证集 AUC = {best_auc:.4f}")
    if best_auc > 0.8:
        print("=> 💡 AUC 非常高 (接近/大于0.8), 说明内部数据跟外部数据分布区别极其明显（Domain Gap 很大）！")
    elif best_auc > 0.6:
        print("=> 💡 AUC 偏高 (0.6 ~ 0.8), 数据有一定域差异，但不至于是完全异构的数据。")
    else:
        print("=> 💡 AUC 在0.5附近随机波动，太棒了！这说明内部数据集和外部数据集几乎同分布。")
    print("="*50)

if __name__ == '__main__':
    main()
