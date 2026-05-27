"""
MIL Attention Visualization — Publication-Quality Figure Generator
Generates Nature-style multi-panel attention heatmap figures.

转置布局 (Transposed Layout):
  Row 0: 列标题 (每列一个类别)
  Row 1: Original chest X-ray
  Row 2: Original X-ray + four bone masks overlaid in distinct colors
  Row 3: Attention heatmap (all bones combined on original image)

四个类别 (No Risk / Low Risk / High Risk / Very High Risk) 各一例，
分别作为四列排布。
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

from mil_model import OsteoporosisMILModel
from feature_dataset import OfflineFeatureDataset

# ===================== 出版级字体与样式设置 =====================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.5,
    'mathtext.fontset': 'stix',
})

# ===================== 配置参数（直接在此修改） =====================
CONFIG = {
    # 训练好的模型权重路径
    "checkpoint": r"BestCheckpoint\best_4cls_ep178_acc0.6792_auc0.8808.pth",
    # 要可视化的患者住院号列表：为空时自动从 Excel 中每类别选一例
    # 若手动指定，则按 [class0, class1, class2, class3] 顺序填写
    "patient_ids": [],
    # 自动选取时跳过的患者 ID（用于换人）
    "skip_ids": ["640608", "511223", "822145", "D1121966", "577199", "272484", "MZ164904", "270883"],
    # Excel 标签文件路径（用于自动选取患者）
    "excel_path": r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\All.xlsx",
    # 离线特征目录
    "feature_dir": r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\OfflineFeatures",
    # 原始图像目录
    "img_dir": r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\Filtered",
    # 分割 mask 目录
    "mask_dir": r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\Filtered_seg_combine",
    # 输出目录
    "output_dir": "attention_vis",
}

# ===================== 常量定义 =====================
NUM_CLASSES = 4
LABEL_NAMES_EN = {0: 'No risk', 1: 'Low risk', 2: 'High risk', 3: 'Very high risk'}
LABEL_MAP = {'无骨折风险': 0, '低骨折风险': 1, '高骨折风险': 2, '极高骨折风险': 3}

TARGET_SHAPES = {
    "scapula": (739, 1162),
    "clavicle": (986, 444),
    "ribs": (952, 2419),
    "spine": (575, 2245)
}
MASK_REL_PATHS = {
    "scapula": r"01肩胛骨\scapulas.png",
    "clavicle": r"02锁骨\clavicles.png",
    "ribs": r"03肋骨\combined_ribs_full.png",
    "spine": r"04胸椎\thoracic spine.png"
}
BONE_ORDER = ["scapula", "clavicle", "ribs", "spine"]
SYMMETRIC_BONES = {"scapula", "clavicle", "ribs"}

# 四块骨头的叠加颜色 (BGR 格式，用于 OpenCV)
BONE_COLORS_BGR = {
    "scapula":  (0, 215, 255),   # 金色
    "clavicle": (255, 191, 0),   # 天蓝
    "ribs":     (71, 99, 255),   # 番茄红
    "spine":    (50, 205, 50),   # 绿色
}
# 图例用的 RGB 归一化颜色
BONE_COLORS_RGB_NORM = {
    "scapula":  (255/255, 215/255, 0/255),
    "clavicle": (0/255, 191/255, 255/255),
    "ribs":     (255/255, 99/255, 71/255),
    "spine":    (50/255, 205/255, 50/255),
}
BONE_LABELS_EN = {
    "scapula": "Scapulae",
    "clavicle": "Clavicles",
    "ribs": "Ribs",
    "spine": "Thoracic spine"
}

PATCH_SIZE = 192
STRIDE = 128


# ===================== 统一图像尺寸 =====================
UNIFORM_SIZE = (1024, 1024)  # (宽, 高) 统一显示尺寸


def _resize_to_uniform(img, target_wh=UNIFORM_SIZE):
    """将图像 resize 到统一尺寸，保持比例并用黑色填充。"""
    tw, th = target_wh
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 创建黑色画布并居中放置
    if len(img.shape) == 3:
        canvas = np.zeros((th, tw, img.shape[2]), dtype=img.dtype)
    else:
        canvas = np.zeros((th, tw), dtype=img.dtype)
    y_off = (th - new_h) // 2
    x_off = (tw - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


# ===================== 自动选取患者（仅选预测正确的） =====================
def auto_select_patients(excel_path, feature_dir, img_dir, mask_dir, model, device, skip_ids=None):
    """
    从 Excel 中自动为四个类别各选一例可用患者。
    要求：模型预测结果必须与真实标签一致（预测正确）。
    skip_ids: 跳过的患者 ID 列表，用于换人。
    """
    skip_set = set(skip_ids or [])
    df = pd.read_excel(excel_path)
    df['住院号'] = df['住院号'].astype(str).str.replace(r'\.0$', '', regex=True)
    df['label'] = df['新标签'].map(LABEL_MAP)
    df = df.dropna(subset=['label', 'Split'])
    df['label'] = df['label'].astype(int)

    available_pts = set(
        f.replace('.pt', '') for f in os.listdir(feature_dir) if f.endswith('.pt')
    )

    selected = {}
    for cls_id in range(NUM_CLASSES):
        candidates = df[df['label'] == cls_id]['住院号'].tolist()
        # 收集所有预测正确的候选者及其置信度，最终选最高的
        correct_candidates = []
        print(f"  [Class {cls_id} {LABEL_NAMES_EN[cls_id]}] 扫描候选者...")
        for pid in candidates:
            if pid not in available_pts:
                continue
            if pid in skip_set:
                continue
            img_path = os.path.join(img_dir, pid + ".png")
            if not os.path.exists(img_path):
                continue
            mask_ok = any(
                os.path.exists(os.path.join(mask_dir, pid, rp))
                for rp in MASK_REL_PATHS.values()
            )
            if not mask_ok:
                continue

            # 推理检查：只选预测正确的患者
            try:
                probs, pred_class, _, _ = get_attention_weights(model, pid, feature_dir, device)
            except Exception:
                continue
            if pred_class != cls_id:
                continue

            conf = probs[pred_class]
            correct_candidates.append((pid, conf))

        if correct_candidates:
            # 按置信度降序，选最高的
            correct_candidates.sort(key=lambda x: x[1], reverse=True)
            best_pid, best_conf = correct_candidates[0]
            selected[cls_id] = best_pid
            print(f"    -> 选中 {best_pid} (置信度 {best_conf:.1%}，共 {len(correct_candidates)} 个正确候选)")
        else:
            print(f"[!] 未找到类别 {LABEL_NAMES_EN[cls_id]} 预测正确的可用患者")

    return [selected.get(c, None) for c in range(NUM_CLASSES)]


# ===================== 工具函数 =====================
def _read_cv2_chinese_path(path, flag=cv2.IMREAD_COLOR):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flag)


def _get_sliding_window_coords(W, H, p_size=PATCH_SIZE, stride=STRIDE):
    coords = []
    for y in range(0, H - p_size + 1, stride):
        for x in range(0, W - p_size + 1, stride):
            coords.append((x, y))
    return coords


# ===================== 注意力推理 =====================
@torch.no_grad()
def get_attention_weights(model, patient_id, feature_dir, device):
    feature_path = os.path.join(feature_dir, f"{patient_id}.pt")
    features_dict = torch.load(feature_path, map_location='cpu', weights_only=False)

    bones_input = {}
    for bone_name, feat in features_dict.items():
        bones_input[bone_name] = feat.unsqueeze(0).to(device)

    model.eval()
    logits, (intra_attn, inter_attn) = model(bones_input)

    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_class = int(np.argmax(probs))

    intra_weights = {}
    for bone_name in BONE_ORDER:
        intra_weights[bone_name] = intra_attn[bone_name][0, :, 0].cpu().numpy()

    inter_weights = inter_attn[0, :, 0].cpu().numpy()
    return probs, pred_class, intra_weights, inter_weights


# ===================== Bone Mask 叠加图 =====================
def _create_mask_overlay(img, mask_dir, patient_id, alpha=0.35):
    """
    在原始胸片上叠加四块骨头的分割 mask，每块骨头使用不同颜色。
    返回 BGR 格式的叠加图。
    """
    overlay = img.copy()
    color_layer = np.zeros_like(img, dtype=np.uint8)

    for bone_name in BONE_ORDER:
        mask_path = os.path.join(mask_dir, patient_id, MASK_REL_PATHS[bone_name])
        mask = _read_cv2_chinese_path(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        # mask 二值化
        _, binary = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
        # 将该骨头区域涂上对应颜色
        color_bgr = BONE_COLORS_BGR[bone_name]
        color_layer[binary > 0] = color_bgr

    # 只在有 mask 的区域做透明叠加，无 mask 区域保持原图
    mask_any = np.any(color_layer > 0, axis=2)
    overlay[mask_any] = cv2.addWeighted(
        img, 1 - alpha, color_layer, alpha, 0
    )[mask_any]

    return overlay


# ===================== 全局注意力热力图 =====================
def _create_global_attention_heatmap(img, mask_dir, patient_id, intra_weights, inter_weights):
    """
    将四块骨头的 patch 注意力权重，按骨间权重加权后，
    映射回原始胸片坐标系，生成一张覆盖全图的注意力热力图。
    """
    h_img, w_img = img.shape[:2]
    global_attn = np.zeros((h_img, w_img), dtype=np.float32)
    global_count = np.zeros((h_img, w_img), dtype=np.float32)

    for bone_idx, bone_name in enumerate(BONE_ORDER):
        bone_weight = inter_weights[bone_idx]  # 骨间权重
        target_w, target_h = TARGET_SHAPES[bone_name]
        coords = _get_sliding_window_coords(target_w, target_h)
        n_per_side = len(coords)

        mask_path = os.path.join(mask_dir, patient_id, MASK_REL_PATHS[bone_name])
        mask = _read_cv2_chinese_path(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        # 收集该骨头的所有 (bone_crop_bbox, attn_per_side) 对
        sides = []
        if bone_name in SYMMETRIC_BONES:
            W_mid = mask.shape[1] // 2
            # 左侧
            mask_L = mask[:, :W_mid]
            coords_L = cv2.findNonZero(mask_L)
            if coords_L is not None:
                sides.append((cv2.boundingRect(coords_L), intra_weights[bone_name][:n_per_side]))
            # 右侧
            mask_R = mask[:, W_mid:]
            coords_R = cv2.findNonZero(mask_R)
            if coords_R is not None:
                bx, by, bw, bh = cv2.boundingRect(coords_R)
                sides.append(((bx + W_mid, by, bw, bh), intra_weights[bone_name][n_per_side:]))
        else:
            coords_nz = cv2.findNonZero(mask)
            if coords_nz is not None:
                sides.append((cv2.boundingRect(coords_nz), intra_weights[bone_name]))

        # 将各 side 的 patch 注意力映射回原图坐标
        for (bx, by, bw, bh), attn_arr in sides:
            # 计算从标准尺寸回到原图裁剪区域的缩放比
            scale_x = bw / target_w
            scale_y = bh / target_h

            n_valid = min(len(coords), len(attn_arr))
            for i in range(n_valid):
                cx, cy = coords[i]
                # 标准坐标 -> 原图坐标
                ox = int(bx + cx * scale_x)
                oy = int(by + cy * scale_y)
                ow = int(PATCH_SIZE * scale_x)
                oh = int(PATCH_SIZE * scale_y)

                # 裁剪到图像边界
                x1 = max(0, ox)
                y1 = max(0, oy)
                x2 = min(w_img, ox + ow)
                y2 = min(h_img, oy + oh)

                if x2 > x1 and y2 > y1:
                    # 用骨间权重 × 骨内patch权重，作为最终像素级注意力
                    val = bone_weight * attn_arr[i]
                    global_attn[y1:y2, x1:x2] += val
                    global_count[y1:y2, x1:x2] += 1.0

    # 均值化 & 归一化
    global_count[global_count == 0] = 1.0
    global_attn = global_attn / global_count

    # 第一次高斯模糊：大半径平滑，消除 patch 块状边界
    blur_ksize = int(min(h_img, w_img) * 0.15) | 1  # 短边 15%，确保奇数
    global_attn = cv2.GaussianBlur(global_attn, (blur_ksize, blur_ksize), 0)

    # 归一化到 [0, 1]
    if global_attn.max() > global_attn.min():
        global_attn = (global_attn - global_attn.min()) / (global_attn.max() - global_attn.min())

    # Gamma 校正：压缩高值、提升低值的可见性
    gamma = 0.4
    global_attn = np.power(global_attn, gamma)

    # 第二次高斯模糊：gamma 之后再平滑，让颜色过渡更自然
    blur_ksize2 = int(min(h_img, w_img) * 0.08) | 1
    global_attn = cv2.GaussianBlur(global_attn, (blur_ksize2, blur_ksize2), 0)

    # JET 伪彩色
    heatmap_color = cv2.applyColorMap((global_attn * 255).astype(np.uint8), cv2.COLORMAP_JET)

    # 在有注意力覆盖的区域做半透明叠加，无覆盖区域保持原图
    has_attn = global_attn > 0.02
    overlay = img.copy()
    blend = cv2.addWeighted(img, 0.45, heatmap_color, 0.55, 0)
    overlay[has_attn] = blend[has_attn]

    return overlay


# ===================== 主函数：转置布局的出版级大图 =====================
def generate_publication_figure(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = cfg['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    # 加载模型
    model = OsteoporosisMILModel(
        config=None, ckpt_path=None, feature_dim=1024, num_classes=NUM_CLASSES,
        freeze_encoder=True, offline_features=True
    ).to(device)

    ckpt = torch.load(cfg['checkpoint'], map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"[*] Model loaded: {cfg['checkpoint']}")

    # 确定四个类别各一例的患者 ID（仅选预测正确的）
    patient_ids = cfg.get('patient_ids', [])
    if not patient_ids or len(patient_ids) < NUM_CLASSES:
        print("[*] 自动从 Excel 中为每个类别选取预测正确的患者...")
        patient_ids = auto_select_patients(
            cfg['excel_path'], cfg['feature_dir'], cfg['img_dir'], cfg['mask_dir'],
            model, device, skip_ids=cfg.get('skip_ids', [])
        )

    # 过滤掉 None
    valid_entries = [(cls_id, pid) for cls_id, pid in enumerate(patient_ids) if pid is not None]
    if not valid_entries:
        print("[!] 没有找到任何可用患者，退出。")
        return

    n_cols = len(valid_entries)  # 每列一个类别
    n_rows = 3  # Original / Mask Overlay / Attention Heatmap
    row_labels = ['Original', 'Bone\nSegmentation', 'Model\nAttention']

    # Nature 双栏全宽 183mm ≈ 7.2 inch
    fig_width_in = 7.2
    col_width = fig_width_in / (n_cols + 0.3)  # 留一点给行标签

    # 统一尺寸后纵横比固定为 1:1
    img_aspect = UNIFORM_SIZE[1] / UNIFORM_SIZE[0]  # H/W
    cell_height = col_width * img_aspect
    fig_height_in = cell_height * n_rows + 0.8  # 额外空间给标题和图例

    fig = plt.figure(figsize=(fig_width_in, fig_height_in))

    # GridSpec: (n_rows+1) 行 × (n_cols) 列
    # 第 0 行为列标题行（类别名称），第 1~3 行为内容行
    total_grid_rows = n_rows + 1
    gs = gridspec.GridSpec(
        total_grid_rows, n_cols, figure=fig,
        height_ratios=[0.06] + [1.0] * n_rows,
        wspace=0.04, hspace=0.06
    )
    fig.subplots_adjust(bottom=0.06, top=0.96, left=0.08, right=0.98)

    # 顶部列标题：每列一个类别名称
    for ci, (cls_id, pid) in enumerate(valid_entries):
        ax_t = fig.add_subplot(gs[0, ci])
        ax_t.text(0.5, 0.3, LABEL_NAMES_EN[cls_id], ha='center', va='center',
                  fontsize=9, fontweight='bold',
                  transform=ax_t.transAxes)
        ax_t.axis('off')

    # 预先为所有患者做推理，收集数据
    patient_data = {}
    for cls_id, pid in valid_entries:
        print(f"\n[*] Processing {LABEL_NAMES_EN[cls_id]}: patient {pid}...")

        try:
            probs, pred_class, intra_weights, inter_weights = get_attention_weights(
                model, pid, cfg['feature_dir'], device)
        except FileNotFoundError:
            print(f"[!] Feature file not found for {pid}, skipping.")
            continue

        pred_label = LABEL_NAMES_EN[pred_class]
        confidence = probs[pred_class]
        print(f"    GT: {LABEL_NAMES_EN[cls_id]} | Pred: {pred_label} ({confidence:.1%})")

        img_path = os.path.join(cfg['img_dir'], pid + ".png")
        img = _read_cv2_chinese_path(img_path)
        if img is None:
            print(f"[!] Cannot read image: {img_path}")
            continue

        patient_data[cls_id] = {
            'pid': pid,
            'img': img,
            'img_rgb': cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
            'img_uniform': _resize_to_uniform(img),
            'probs': probs,
            'pred_class': pred_class,
            'pred_label': pred_label,
            'confidence': confidence,
            'intra_weights': intra_weights,
            'inter_weights': inter_weights,
        }

    # 填充网格：行=图像类型，列=类别
    for ci, (cls_id, pid) in enumerate(valid_entries):
        if cls_id not in patient_data:
            continue
        d = patient_data[cls_id]

        # 统一尺寸的原始图像（用于所有行的显示）
        img_u = d['img_uniform']

        # ---- Row 0 (grid row 1): Original X-ray ----
        ax0 = fig.add_subplot(gs[1, ci])
        img_u_rgb = cv2.cvtColor(img_u, cv2.COLOR_BGR2RGB)
        ax0.imshow(img_u_rgb)
        if ci == 0:
            ax0.set_ylabel(row_labels[0], fontsize=7, fontweight='bold',
                           rotation=90, labelpad=8, va='center')
        _style_ax(ax0)

        # ---- Row 1 (grid row 2): Bone Segmentation Overlay ----
        ax1 = fig.add_subplot(gs[2, ci])
        mask_overlay = _create_mask_overlay(d['img'], cfg['mask_dir'], pid, alpha=0.4)
        mask_overlay_u = _resize_to_uniform(mask_overlay)
        mask_overlay_rgb = cv2.cvtColor(mask_overlay_u, cv2.COLOR_BGR2RGB)
        ax1.imshow(mask_overlay_rgb)
        if ci == 0:
            ax1.set_ylabel(row_labels[1], fontsize=7, fontweight='bold',
                           rotation=90, labelpad=8, va='center')
        _style_ax(ax1)

        # ---- Row 2 (grid row 3): Model Attention Heatmap ----
        ax2 = fig.add_subplot(gs[3, ci])
        attn_overlay = _create_global_attention_heatmap(
            d['img'], cfg['mask_dir'], pid, d['intra_weights'], d['inter_weights'])
        attn_overlay_u = _resize_to_uniform(attn_overlay)
        attn_overlay_rgb = cv2.cvtColor(attn_overlay_u, cv2.COLOR_BGR2RGB)
        ax2.imshow(attn_overlay_rgb)
        if ci == 0:
            ax2.set_ylabel(row_labels[2], fontsize=7, fontweight='bold',
                           rotation=90, labelpad=8, va='center')
        # 在注意力图底部标注预测结果
        pred_text = f"Pred: {d['pred_label']} ({d['confidence']:.0%})"
        ax2.text(0.5, -0.02, pred_text, ha='center', va='top',
                 fontsize=6, color='#333333',
                 transform=ax2.transAxes)
        _style_ax(ax2)

    # ---- 底部：mask 颜色图例 ----
    legend_handles = [
        Patch(facecolor=BONE_COLORS_RGB_NORM[b], edgecolor='black',
              linewidth=0.4, label=BONE_LABELS_EN[b])
        for b in BONE_ORDER
    ]
    fig.legend(handles=legend_handles, loc='lower center',
              ncol=4, fontsize=7, frameon=False,
              bbox_to_anchor=(0.35, -0.005), handlelength=1.2, handletextpad=0.4,
              columnspacing=1.0)

    # ---- 底部：JET colorbar ----
    cbar_ax = fig.add_axes([0.68, 0.005, 0.25, 0.012])
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_ticks([0, 0.5, 1.0])
    cbar.set_ticklabels(['Low', 'Medium', 'High'], fontsize=6)
    cbar.ax.tick_params(size=1.5, width=0.3)
    cbar.outline.set_linewidth(0.3)
    cbar.set_label('Attention weight', fontsize=7, labelpad=2)

    # ---- 保存 ----
    for fmt in ['pdf', 'png', 'tiff']:
        save_path = os.path.join(output_dir, f"fig_attention_heatmap.{fmt}")
        save_kwargs = {}
        if fmt == 'tiff':
            save_kwargs['pil_kwargs'] = {"compression": "tiff_lzw"}
        fig.savefig(save_path, format=fmt, bbox_inches='tight',
                    pad_inches=0.05, **save_kwargs)
        print(f"  {fmt.upper():>4s} -> {save_path}")

    plt.close(fig)
    print(f"\n[Done] Publication-quality figures saved to: {output_dir}/")


def _style_ax(ax):
    """统一的 axes 样式：去刻度、细边框"""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.3)
        spine.set_color('#444444')


if __name__ == '__main__':
    generate_publication_figure(CONFIG)
