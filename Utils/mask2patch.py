import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from Utils.tools import cv_imread, cv_imwrite

# ================= 1. 全局配置与路径设定 =================
# 当前处理的医院名称（用于多中心数据溯源）
HOSPITAL_NAME = "江门市中心医院"
HOSPITAL_PREFIX = "JM"  # 用于 Patch 文件名前缀，缩短文件名

# 核心路径配置 (请使用 r 前缀)
IMG_DIR = r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered"
MASK_BASE_DIR = r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered_seg_combine"

# 输出路径 (建议统一放在一个专门给 Swin-MAE 预训练的数据集文件夹里)
OUTPUT_PATCH_DIR = r"D:\Data\Jmszxyy\骨松四分类\Dataset\Swin_MAE_Pretrain\Patches"
OUTPUT_CSV_PATH = r"D:\Data\Jmszxyy\骨松四分类\Dataset\Swin_MAE_Pretrain\swin_mae_metadata.csv"

# ================= 2. 精确的目录层级映射 =================
# 字典的值为：相对病人文件夹的后续路径
MASK_REL_PATHS = {
    'Scapula': os.path.join('01肩胛骨', 'scapulas.png'),
    'Clavicle': os.path.join('02锁骨', 'clavicles.png'),
    'Rib': os.path.join('03肋骨', 'combined_ribs_full.png'),
    'Thoracic': os.path.join('04胸椎', 'thoracic spine.png')
}
BONE_NAMES = list(MASK_REL_PATHS.keys())

# ================= 3. 切片核心参数 =================
PATCH_SIZE = 224  # Patch尺寸
STRIDE = 224  # 滑动步长
BONE_THRESHOLD = 0.20  # 骨骼像素占比阈值 (20%)


def process_single_image(img_filename):
    """处理单张高分辨率CXR及其嵌套的Mask文件"""
    img_path = os.path.join(IMG_DIR, img_filename)

    # 读取原图 (默认灰度图)
    img = cv_imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []

    h, w = img.shape[:2]

    # 获取病人ID (例如从 "190067.png" 提取 "190067")
    base_name = os.path.splitext(img_filename)[0]

    # 锁定该病人的 Mask 根目录
    patient_mask_dir = os.path.join(MASK_BASE_DIR, base_name)
    if not os.path.exists(patient_mask_dir):
        return []  # 如果找不到这个病人的Mask文件夹，直接跳过

    # 初始化 4 通道矩阵
    mask_stack = np.zeros((h, w, 4), dtype=np.uint8)

    for idx, bone_name in enumerate(BONE_NAMES):
        # 拼接出绝对精准的路径
        rel_path = MASK_REL_PATHS[bone_name]
        mask_path = os.path.join(patient_mask_dir, rel_path)

        if os.path.exists(mask_path):
            m = cv_imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if m is not None:
                # 形状对齐保险
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                mask_stack[:, :, idx] = (m > 127).astype(np.uint8)

    # 融合全局骨骼Mask
    global_mask = np.max(mask_stack, axis=2)

    records = []

    # 核心：滑动窗口切片
    for y in range(0, h - PATCH_SIZE + 1, STRIDE):
        for x in range(0, w - PATCH_SIZE + 1, STRIDE):

            patch_global_mask = global_mask[y: y + PATCH_SIZE, x: x + PATCH_SIZE]
            bone_ratio = np.sum(patch_global_mask) / (PATCH_SIZE * PATCH_SIZE)

            if bone_ratio >= BONE_THRESHOLD:
                img_patch = img[y: y + PATCH_SIZE, x: x + PATCH_SIZE]
                patch_mask_stack = mask_stack[y: y + PATCH_SIZE, x: x + PATCH_SIZE, :]

                # 计算这块Patch里谁是“老大”
                bone_areas = np.sum(patch_mask_stack, axis=(0, 1))
                dominant_bone_idx = np.argmax(bone_areas)
                dominant_bone_name = BONE_NAMES[dominant_bone_idx]

                # 命名加上了医院前缀，避免多中心数据融合时重名
                patch_filename = f"{HOSPITAL_PREFIX}_{base_name}_x{x}_y{y}.png"
                patch_save_path = os.path.join(OUTPUT_PATCH_DIR, patch_filename)

                # 保存Patch
                cv_imwrite(patch_save_path, img_patch)

                # 记录极其丰富的元数据 (为了一区论文的多维度分析打好基础)
                records.append({
                    'Patch_ID': patch_filename,
                    'Original_CXR_ID': img_filename,
                    'Patient_ID': base_name,
                    'Hospital_Source': HOSPITAL_NAME,  # 记录医院来源
                    'X_Coord': x,
                    'Y_Coord': y,
                    'Dominant_Bone': dominant_bone_name,
                    'Bone_Ratio': round(bone_ratio, 4)
                })

    return records


def main():
    # 自动创建预训练数据集的文件夹
    os.makedirs(OUTPUT_PATCH_DIR, exist_ok=True)

    # 如果 CSV 已经存在，我们选择追加模式 (方便你跑完广州的数据，再无缝跑江门的数据)
    file_exists = os.path.isfile(OUTPUT_CSV_PATH)
    all_records = []

    image_files = [f for f in os.listdir(IMG_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))]
    print(f"[{HOSPITAL_NAME}] 初始化完毕，发现 {len(image_files)} 张高清原图。")

    for img_filename in tqdm(image_files, desc="切片并提取纹理中"):
        records = process_single_image(img_filename)
        all_records.extend(records)

    df = pd.DataFrame(all_records)

    # 保存策略：如果文件存在，追加写入（不写表头）；不存在则新建
    if file_exists:
        df.to_csv(OUTPUT_CSV_PATH, mode='a', header=False, index=False)
        print("\n元数据已追加到现有的 CSV 文件中！")
    else:
        df.to_csv(OUTPUT_CSV_PATH, index=False)
        print("\n已创建全新的元数据 CSV 文件！")

    print("\n============== 处理报告 ==============")
    print(f"医院批次: {HOSPITAL_NAME}")
    print(f"生成的有效骨骼 Patch 数: {len(all_records)}")
    if not df.empty:
        print("\n本次处理的各骨骼 Patch 数量分布：")
        print(df['Dominant_Bone'].value_counts().to_string())
    print("======================================")


if __name__ == '__main__':
    main()