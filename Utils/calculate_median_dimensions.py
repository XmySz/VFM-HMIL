import os
import cv2
import glob
import numpy as np

base_mask_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered_seg_combine"

# 存放每个类别骨头的所有 高(h) 和 宽(w)
stats = {
    "scapula": {"h": [], "w": []},
    "clavicle": {"h": [], "w": []},
    "ribs": {"h": [], "w": []},
    "spine": {"h": [], "w": []}
}

paths_map = {
    "scapula": r"01肩胛骨\scapulas.png",
    "clavicle": r"02锁骨\clavicles.png",
    "ribs": r"03肋骨\combined_ribs_full.png", # 直接用合并的肋骨
    "spine": r"04胸椎\thoracic spine.png"
}

patient_dirs = os.listdir(base_mask_dir)

for p_dir in patient_dirs:
    for bone_name, rel_path in paths_map.items():
        mask_path = os.path.join(base_mask_dir, p_dir, rel_path)
        if os.path.exists(mask_path):
            # 使用 cv2.imdecode 来支持包含中文路径的读取
            mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"Warning: 无法读取文件 {mask_path}")
                continue

            # 对于肩胛骨、锁骨、肋骨这些对称的双侧骨骼，将其从中间切开分别计算外接矩形
            if bone_name in ["scapula", "clavicle", "ribs"]:
                W_mid = mask.shape[1] // 2
                
                # 左半边
                mask_L = mask[:, :W_mid]
                coords_L = cv2.findNonZero(mask_L)
                if coords_L is not None:
                    _, _, w_l, h_l = cv2.boundingRect(coords_L)
                    stats[bone_name]["h"].append(h_l)
                    stats[bone_name]["w"].append(w_l)
                
                # 右半边
                mask_R = mask[:, W_mid:]
                coords_R = cv2.findNonZero(mask_R)
                if coords_R is not None:
                    _, _, w_r, h_r = cv2.boundingRect(coords_R)
                    stats[bone_name]["h"].append(h_r)
                    stats[bone_name]["w"].append(w_r)
                    
            else:
                # 处于人体中央的骨骼（如胸椎 spine），直接算整体
                coords = cv2.findNonZero(mask)
                if coords is not None:
                    _, _, w, h = cv2.boundingRect(coords)
                    stats[bone_name]["h"].append(h)
                    stats[bone_name]["w"].append(w)

# 计算“中位数”作为最终你的标准模板 shape
target_shapes = {}
for bone in stats:
    median_h = int(np.median(stats[bone]["h"]))
    median_w = int(np.median(stats[bone]["w"]))
    target_shapes[bone] = (median_w, median_h) # 注意 OpenCV 的 resize 是 (W, H)
    print(f"[{bone}] 选定标准长宽为: 宽 {median_w} x 高 {median_h}")
