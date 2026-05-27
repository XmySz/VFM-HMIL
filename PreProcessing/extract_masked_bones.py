"""
骨头掩膜提取脚本
功能：将原图按四块骨头的 mask 进行掩膜操作，提取骨骼区域并保存。
- 肩胛骨 (scapula): 分左右两侧
- 锁骨 (clavicle): 分左右两侧
- 肋骨 (ribs): 整体提取
- 胸椎 (spine): 整体提取

输入：
  - Filtered/ 目录下的原始胸片 PNG 图像
  - Filtered_seg_combine/ 目录下各病例对应的骨头 mask

输出：
  - MaskedBones/<病例ID>/ 目录下存放各骨头的掩膜裁剪结果
"""

import os
import cv2
import numpy as np
from tqdm import tqdm


def load_image(path):
    """使用 imdecode 兼容中文路径"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_mask(path):
    """使用 imdecode 兼容中文路径"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def apply_mask_and_crop(img, mask):
    """
    用 mask 掩膜原图，再按 mask 边界框裁剪出来。
    返回裁剪后的彩色骨骼图像（背景为黑色）。
    """
    if mask is None or img is None:
        return None
    
    # 二值化 mask
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    # 找到 mask 的非零区域用于裁剪
    coords = cv2.findNonZero(binary)
    if coords is None:
        return None
    
    bx, by, bw, bh = cv2.boundingRect(coords)
    
    # 掩膜操作：只保留 mask 区域
    masked = cv2.bitwise_and(img, img, mask=binary)
    
    # 裁剪到边界框
    cropped = masked[by:by+bh, bx:bx+bw]
    return cropped


def save_image(img, path):
    """使用 imencode 兼容中文路径保存"""
    _, buf = cv2.imencode('.png', img)
    buf.tofile(path)


def process_patient(patient_id, img_dir, mask_dir, output_dir):
    """处理单个病例：对四块骨头进行掩膜提取"""
    
    img_path = os.path.join(img_dir, f"{patient_id}.png")
    img = load_image(img_path)
    if img is None:
        print(f"  ⚠️ 跳过 {patient_id}: 无法读取原图")
        return
    
    # 病例输出文件夹
    patient_out = os.path.join(output_dir, patient_id)
    os.makedirs(patient_out, exist_ok=True)
    
    # mask 文件映射
    mask_paths = {
        "scapula": os.path.join(mask_dir, patient_id, r"01肩胛骨\scapulas.png"),
        "clavicle": os.path.join(mask_dir, patient_id, r"02锁骨\clavicles.png"),
        "ribs": os.path.join(mask_dir, patient_id, r"03肋骨\combined_ribs_full.png"),
        "spine": os.path.join(mask_dir, patient_id, r"04胸椎\thoracic spine.png"),
    }
    
    # ---- 肩胛骨：分左右 ----
    mask = load_mask(mask_paths["scapula"])
    if mask is not None:
        W_mid = mask.shape[1] // 2
        
        # 左侧肩胛骨
        mask_L = mask.copy()
        mask_L[:, W_mid:] = 0  # 右半置零
        crop_L = apply_mask_and_crop(img, mask_L)
        if crop_L is not None:
            save_image(crop_L, os.path.join(patient_out, "scapula_left.png"))
        
        # 右侧肩胛骨
        mask_R = mask.copy()
        mask_R[:, :W_mid] = 0  # 左半置零
        crop_R = apply_mask_and_crop(img, mask_R)
        if crop_R is not None:
            save_image(crop_R, os.path.join(patient_out, "scapula_right.png"))
    
    # ---- 锁骨：分左右 ----
    mask = load_mask(mask_paths["clavicle"])
    if mask is not None:
        W_mid = mask.shape[1] // 2
        
        mask_L = mask.copy()
        mask_L[:, W_mid:] = 0
        crop_L = apply_mask_and_crop(img, mask_L)
        if crop_L is not None:
            save_image(crop_L, os.path.join(patient_out, "clavicle_left.png"))
        
        mask_R = mask.copy()
        mask_R[:, :W_mid] = 0
        crop_R = apply_mask_and_crop(img, mask_R)
        if crop_R is not None:
            save_image(crop_R, os.path.join(patient_out, "clavicle_right.png"))
    
    # ---- 肋骨：整体提取 ----
    mask = load_mask(mask_paths["ribs"])
    crop = apply_mask_and_crop(img, mask)
    if crop is not None:
        save_image(crop, os.path.join(patient_out, "ribs.png"))
    
    # ---- 胸椎：整体提取 ----
    mask = load_mask(mask_paths["spine"])
    crop = apply_mask_and_crop(img, mask)
    if crop is not None:
        save_image(crop, os.path.join(patient_out, "spine.png"))


def main():
    img_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\ExternalTest2\Filtered"
    mask_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\ExternalTest2\Filtered_seg_combine"
    output_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\ExternalTest2\MaskedBones"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有病例 ID
    image_files = [f for f in os.listdir(img_dir) if f.endswith(".png")]
    patient_ids = [f.replace(".png", "") for f in image_files]
    
    print(f"[*] 共发现 {len(patient_ids)} 例病例，开始骨骼掩膜提取...")
    print(f"    输入图像: {img_dir}")
    print(f"    Mask目录: {mask_dir}")
    print(f"    输出目录: {output_dir}")
    print(f"    每个病例输出: scapula_left/right, clavicle_left/right, ribs, spine\n")
    
    for patient_id in tqdm(patient_ids, desc="掩膜提取"):
        process_patient(patient_id, img_dir, mask_dir, output_dir)
    
    print(f"\n✅ 全部完成！结果保存在: {output_dir}")


if __name__ == "__main__":
    main()
