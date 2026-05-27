import os
import glob
import cv2
import numpy as np
from pathlib import Path
from tools import cv_imread, cv_imwrite

# ==========================================
# 核心合并逻辑
# ==========================================
def combine_rib_masks(directory_path, output_filename="combined_ribs_full.png"):
    """把指定文件夹下的所有 PNG 图片合并为一张"""
    dir_path_str = str(directory_path)

    # 查找所有 png 文件
    image_files = glob.glob(os.path.join(dir_path_str, "*.png"))

    if not image_files:
        return False

    first_image_shape = None
    merged_image = None
    count = 0

    for file_path in image_files:
        # 避开已经合并过的文件（防止重复运行导致错误）
        if output_filename in os.path.basename(file_path):
            continue

        # 使用修复后的中文读取函数！
        current_image = cv_imread(file_path, cv2.IMREAD_GRAYSCALE)

        if current_image is None:
            continue

        # 初始化合并用的黑色底图
        if merged_image is None:
            merged_image = np.zeros_like(current_image)
            first_image_shape = current_image.shape

        # 检查尺寸是否一致
        if current_image.shape != first_image_shape:
            print(f"    [警告] 尺寸不匹配，跳过: {os.path.basename(file_path)}")
            continue

        # 将当前肋骨“叠加”到总图上 (按位或操作)
        merged_image = cv2.bitwise_or(merged_image, current_image)
        count += 1

    # 如果成功处理了图片，则保存
    if count > 0 and merged_image is not None:
        output_path = os.path.join(dir_path_str, output_filename)
        # 使用修复后的中文保存函数！
        cv_imwrite(output_path, merged_image)
        print(f"    -> 成功合成 {count} 根肋骨，已保存为: {output_filename}")
        return True

    return False


# ==========================================
# 批量遍历处理
# ==========================================
def batch_process_dataset(root_dir_path):
    """遍历所有病例文件夹，自动处理里面的 '03肋骨' 目录"""
    root_dir = Path(root_dir_path)
    if not root_dir.exists():
        print(f"错误: 找不到根目录 {root_dir_path}")
        return

    print(f"开始扫描目录: {root_dir}")
    processed_cases = 0

    # 遍历 Filtered_seg_conbine 下的所有病例文件夹
    for case_folder in root_dir.iterdir():
        if case_folder.is_dir():
            # 定位到该病例下的 "03肋骨" 文件夹
            rib_folder = case_folder / "03肋骨"

            if rib_folder.exists() and rib_folder.is_dir():
                print(f"\n正在处理病例: {case_folder.name}")
                success = combine_rib_masks(rib_folder)
                if success:
                    processed_cases += 1
            else:
                print(f"\n[跳过] 病例 {case_folder.name} 中没有找到 '03肋骨' 文件夹")

    print(f"\n全部处理完毕！共成功处理了 {processed_cases} 个病例的肋骨合并。")


if __name__ == "__main__":
    # 填入你刚才整理好的全新根目录路径
    # 注意前面的 'r' 不要丢掉
    dataset_root = r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered_seg_combine"

    # 运行批量处理
    batch_process_dataset(dataset_root)