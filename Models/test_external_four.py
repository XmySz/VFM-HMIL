"""
骨质疏松四分类 -- 外部测试集评估脚本 (纯指标输出)
评估指标包括:
  - 总体准确率 (Overall Accuracy)
  - 每类准确率 (Per-class Accuracy)
  - 宏平均 AUC (Macro AUC, One-vs-Rest)
  - 每类 AUC
  - 混淆矩阵 (Confusion Matrix)
  - 分类报告 (Precision / Recall / F1)

推理结果 (labels.npy / preds.npy / probs.npy) 保存至 output_dir,
可由 plots/ 下的独立脚本读取并绘制论文级图表。
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    classification_report,
    accuracy_score,
)
from collections import Counter
from tqdm import tqdm

# ---- 项目内部模块 ----
from feature_dataset import OfflineFeatureDataset
from mil_model import OsteoporosisMILModel

# ===================== 四分类标签体系 =====================
NUM_CLASSES = 4
LABEL_NAMES = {0: "无骨折风险", 1: "低骨折风险", 2: "高骨折风险", 3: "极高骨折风险"}


# ======================== 参数解析 ========================
def get_args():
    """命令行参数解析"""
    parser = argparse.ArgumentParser("四分类外部测试集评估")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=r"output_weights\best_4cls_ep178_acc0.6792_auc0.8808.pth",
        help="训练好的模型权重路径 (.pth)",
    )
    parser.add_argument(
        "--excel_path",
        type=str,
        default=r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\All.xlsx",
        help="统一标签 Excel 路径 (包含 Split 列)",
    )
    parser.add_argument(
        "--feature_dir",
        type=str,
        default=r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\OfflineFeatures",
        help="统一离线特征目录",
    )
    parser.add_argument(
        "--split",
        type=str,
        nargs="+",
        default=["Test2"],
        help="要评估的数据集划分，可多选，如: --split Test1 Test2",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="test_results",
        help="评估结果输出目录",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


# =================== 数据准备 (从 All.xlsx 按 Split 筛选) ===================
def prepare_test_data(excel_path: str, feature_dir: str, split_names: list):
    """
    从 All.xlsx 中按 Split 列筛选指定集的数据。
    标签映射:
      无骨折风险    -> 0
      低骨折风险    -> 1
      高骨折风险    -> 2
      极高骨折风险  -> 3
    仅保留在 feature_dir 中存在对应 .pt 文件的样本。
    """
    label_map = {
        "无骨折风险": 0,
        "低骨折风险": 1,
        "高骨折风险": 2,
        "极高骨折风险": 3,
    }

    df = pd.read_excel(excel_path)

    # 筛选指定的数据集划分
    df = df[df["Split"].isin(split_names)].copy()
    split_desc = "+".join(split_names)
    print(f"[*] 从 All.xlsx 中筛选 Split = {split_names}, 共 {len(df)} 条记录")

    # 住院号标准化
    df["住院号"] = df["住院号"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["label"] = df["新标签"].map(label_map)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    patient_to_label = dict(zip(df["住院号"], df["label"]))

    # 匹配特征文件
    valid_images = []
    valid_labels = []
    available_pts = {f for f in os.listdir(feature_dir) if f.endswith(".pt")}
    for patient_id, label in patient_to_label.items():
        pt_file = f"{patient_id}.pt"
        if pt_file in available_pts:
            valid_images.append(patient_id)
            valid_labels.append(label)

    # ---- 打印加载统计 ----
    print(f"[*] {split_desc}: 成功匹配 {len(valid_images)} 个特征文件 (共 {len(patient_to_label)} 个患者)")
    counts = Counter(valid_labels)
    for c in range(NUM_CLASSES):
        print(f"    [{LABEL_NAMES[c]}] 样本数: {counts.get(c, 0)}")

    if len(patient_to_label) - len(valid_images) > 0:
        print(f"    [!] 缺失特征文件: {len(patient_to_label) - len(valid_images)} 个患者")

    return valid_images, valid_labels


# =================== 评估核心函数 ===================
@torch.no_grad()
def evaluate(model, dataloader, device):
    """
    对整个测试集进行推理，收集预测结果和 softmax 概率
    返回:
      all_labels: [N]  真实标签
      all_preds:  [N]  预测标签
      all_probs:  [N, NUM_CLASSES]  softmax 概率
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    pbar = tqdm(dataloader, desc="Testing")
    for bones_dict, labels in pbar:
        for k in bones_dict.keys():
            bones_dict[k] = bones_dict[k].to(device)
        labels = labels.to(device)

        logits, _ = model(bones_dict)
        probs = torch.softmax(logits, dim=1)
        _, predicted = torch.max(logits, 1)

        all_labels.append(labels.cpu())
        all_preds.append(predicted.cpu())
        all_probs.append(probs.cpu())

    all_labels = torch.cat(all_labels).numpy()
    all_preds = torch.cat(all_preds).numpy()
    all_probs = torch.cat(all_probs).numpy()
    return all_labels, all_preds, all_probs


# =================== 指标计算 ===================
def compute_metrics(labels_np, preds_np, probs_np):
    """计算所有评估指标，返回结果字典"""
    # 1) 总体准确率
    overall_acc = accuracy_score(labels_np, preds_np)

    # 2) 每类准确率
    per_class_acc = {}
    for c in range(NUM_CLASSES):
        mask = labels_np == c
        if mask.sum() > 0:
            per_class_acc[c] = (preds_np[mask] == c).sum() / mask.sum()
        else:
            per_class_acc[c] = 0.0

    # 3) 宏平均 AUC (One-vs-Rest)
    onehot = np.zeros((len(labels_np), NUM_CLASSES))
    for i, l in enumerate(labels_np):
        onehot[i, l] = 1
    try:
        macro_auc = roc_auc_score(onehot, probs_np, multi_class="ovr", average="macro")
    except Exception:
        macro_auc = 0.0

    # 4) 每类 AUC
    per_class_auc = {}
    for c in range(NUM_CLASSES):
        try:
            per_class_auc[c] = roc_auc_score(onehot[:, c], probs_np[:, c])
        except Exception:
            per_class_auc[c] = 0.0

    # 5) 混淆矩阵
    cm = confusion_matrix(labels_np, preds_np, labels=list(range(NUM_CLASSES)))

    # 6) 分类报告
    target_names = [LABEL_NAMES[c] for c in range(NUM_CLASSES)]
    report = classification_report(
        labels_np, preds_np, target_names=target_names, digits=4, zero_division=0
    )

    return {
        "overall_acc": overall_acc,
        "per_class_acc": per_class_acc,
        "macro_auc": macro_auc,
        "per_class_auc": per_class_auc,
        "confusion_matrix": cm,
        "classification_report": report,
    }


# =================== 保存预测结果到 Excel ===================
def save_predictions_to_excel(excel_path, split_names, test_images, preds_np, output_dir, split_desc):
    """将测试集的预测结果和对错标记写回到原始 Excel 中并保存"""
    df = pd.read_excel(excel_path)
    df = df[df["Split"].isin(split_names)].copy()
    df_compare_id = df["住院号"].astype(str).str.replace(r"\.0$", "", regex=True)

    pred_dict = {pid: pred for pid, pred in zip(test_images, preds_np)}

    df["模型预测类别_数值"] = df_compare_id.map(pred_dict)
    df["模型预测类别"] = df["模型预测类别_数值"].map(
        {0: "无骨折风险", 1: "低骨折风险", 2: "高骨折风险", 3: "极高骨折风险"}
    )

    label_map = {"无骨折风险": 0, "低骨折风险": 1, "高骨折风险": 2, "极高骨折风险": 3}
    df["真实四分类_数值"] = df["新标签"].map(label_map)
    df["预测是否正确"] = "未参与分类(无特征或无标签)"

    valid_mask = df["模型预测类别_数值"].notna()
    correct_mask = valid_mask & (df["模型预测类别_数值"] == df["真实四分类_数值"])
    wrong_mask = valid_mask & (df["模型预测类别_数值"] != df["真实四分类_数值"])

    df.loc[correct_mask, "预测是否正确"] = "是"
    df.loc[wrong_mask, "预测是否正确"] = "否"

    df = df.drop(columns=["模型预测类别_数值", "真实四分类_数值"])

    out_name = f"{split_desc}_with_predictions.xlsx"
    target_path = os.path.join(output_dir, out_name)
    df.to_excel(target_path, index=False)
    print(f"[OK] 包含预测结果的 Excel 已保存至: {target_path}")


# =================== 主流程 ===================
def main():
    args = get_args()

    # ---- 创建输出目录 ----
    os.makedirs(args.output_dir, exist_ok=True)

    split_desc = "+".join(args.split)
    print(f"\n{'='*60}")
    print(f"  评估数据集: {split_desc}")
    print(f"  标签来源: {args.excel_path}")
    print(f"  特征目录: {args.feature_dir}")
    print(f"{'='*60}\n")

    # ---- 准备测试集数据 ----
    test_images, test_labels = prepare_test_data(args.excel_path, args.feature_dir, args.split)
    if len(test_images) == 0:
        print("[FAIL] 未匹配到任何样本，请检查 Excel 和特征文件目录!")
        sys.exit(1)

    test_dataset = OfflineFeatureDataset(test_images, args.feature_dir, test_labels)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # ---- 加载模型 ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OsteoporosisMILModel(
        config=None,
        ckpt_path=None,
        feature_dim=1024,
        num_classes=NUM_CLASSES,
        freeze_encoder=True,
        offline_features=True,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[OK] 已加载权重: {args.checkpoint}")
        if "epoch" in ckpt:
            print(f"    来源 Epoch: {ckpt['epoch']}")
        if "val_acc" in ckpt:
            print(f"    训练时 Val ACC: {ckpt['val_acc']:.4f}")
        if "val_auc" in ckpt:
            print(f"    训练时 Val AUC: {ckpt['val_auc']:.4f}")
    else:
        model.load_state_dict(ckpt)
        print(f"[OK] 已加载权重 (raw state_dict): {args.checkpoint}")

    # ---- 推理 ----
    print(f"\n{'='*60}")
    print(f"  开始 {split_desc} 推理...")
    print(f"{'='*60}")
    labels_np, preds_np, probs_np = evaluate(model, test_loader, device)

    # ---- 保存推理结果 (.npy), 供 plots/ 下脚本独立使用 ----
    np.save(os.path.join(args.output_dir, f"{split_desc}_labels.npy"), labels_np)
    np.save(os.path.join(args.output_dir, f"{split_desc}_preds.npy"), preds_np)
    np.save(os.path.join(args.output_dir, f"{split_desc}_probs.npy"), probs_np)
    print(f"[OK] 推理结果已保存至 {args.output_dir}/{split_desc}_*.npy")

    # ---- 计算指标 ----
    metrics = compute_metrics(labels_np, preds_np, probs_np)

    # ---- 打印结果 ----
    print(f"\n{'='*60}")
    print(f"  {split_desc} 评估结果")
    print(f"{'='*60}")
    print(f"  总体准确率 (Accuracy):  {metrics['overall_acc']:.4f}")
    print(f"  宏平均 AUC (Macro AUC): {metrics['macro_auc']:.4f}")
    print()

    print("  -- 每类准确率 --")
    for c in range(NUM_CLASSES):
        print(f"    [{LABEL_NAMES[c]}] Accuracy: {metrics['per_class_acc'][c]:.4f}")
    print()

    print("  -- 每类 AUC --")
    for c in range(NUM_CLASSES):
        print(f"    [{LABEL_NAMES[c]}] AUC: {metrics['per_class_auc'][c]:.4f}")
    print()

    print("  -- 混淆矩阵 --")
    print(metrics["confusion_matrix"])
    print()

    print("  -- 分类报告 (Precision / Recall / F1) --")
    print(metrics["classification_report"])

    # ---- 保存文本报告 ----
    report_path = os.path.join(args.output_dir, f"{split_desc}_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"骨质疏松四分类 -- {split_desc} 评估报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"模型权重: {args.checkpoint}\n")
        f.write(f"数据来源: {args.excel_path}\n")
        f.write(f"特征目录: {args.feature_dir}\n")
        f.write(f"数据集划分: {split_desc}\n")
        f.write(f"测试样本数: {len(test_images)}\n\n")
        f.write(f"总体准确率 (Accuracy):  {metrics['overall_acc']:.4f}\n")
        f.write(f"宏平均 AUC (Macro AUC): {metrics['macro_auc']:.4f}\n\n")
        f.write("每类准确率:\n")
        for c in range(NUM_CLASSES):
            f.write(f"  [{LABEL_NAMES[c]}] Accuracy: {metrics['per_class_acc'][c]:.4f}\n")
        f.write("\n每类 AUC:\n")
        for c in range(NUM_CLASSES):
            f.write(f"  [{LABEL_NAMES[c]}] AUC: {metrics['per_class_auc'][c]:.4f}\n")
        f.write(f"\n混淆矩阵:\n{metrics['confusion_matrix']}\n\n")
        f.write(f"分类报告:\n{metrics['classification_report']}\n")
    print(f"\n[OK] 文本报告已保存: {report_path}")

    # ---- 导出带有预测标记的 Excel ----
    save_predictions_to_excel(args.excel_path, args.split, test_images, preds_np, args.output_dir, split_desc)

    print(f"\n[DONE] {split_desc} 评估完成!")
    print(f"  如需绘图, 请运行:")
    print(f"    python plots/plot_roc.py --results_dir {args.output_dir} --split {split_desc}")
    print(f"    python plots/plot_calibration.py --results_dir {args.output_dir} --split {split_desc}")
    print(f"    python plots/plot_confusion_matrix.py --results_dir {args.output_dir} --split {split_desc}")


if __name__ == "__main__":
    main()
