import shutil
from pathlib import Path

# 定义路径 (使用 r 前缀避免 Windows 路径中的反斜杠转义问题)
template_dir = Path(r"D:\Data\Jmszxyy\骨松四分类\Dataset\分割文件模板")
source_dir = Path(r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered_seg")
target_dir = Path(r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered_seg_combine")


def organize_dataset():
    # 步骤 1: 读取模板目录，学习文件归属映射关系
    file_mapping = {}
    template_subdirs = []

    if not template_dir.exists():
        print(f"错误：模板目录不存在，请检查路径 -> {template_dir}")
        return

    print("正在读取模板结构...")
    for sub_dir in template_dir.iterdir():
        if sub_dir.is_dir():
            template_subdirs.append(sub_dir.name)  # 记录子目录名 (如 '01肩胛骨')
            for file_path in sub_dir.iterdir():
                if file_path.is_file():
                    # 建立映射: 文件名 -> 归属的子目录名
                    file_mapping[file_path.name] = sub_dir.name

    print(f"成功读取模板！共发现 {len(template_subdirs)} 个分类目录，{len(file_mapping)} 个文件映射关系。")

    # 步骤 2: 处理目标数据目录
    if not source_dir.exists():
        print(f"错误：源数据目录不存在，请检查路径 -> {source_dir}")
        return

    # 创建新的根目录
    target_dir.mkdir(parents=True, exist_ok=True)

    print("\n开始处理数据并重构目录结构...")
    processed_folders = 0

    # 遍历 Filtered_seg 下的所有子目录 (通常是每个病人的文件夹)
    for case_folder in source_dir.iterdir():
        if case_folder.is_dir():
            # 在新根目录下创建对应的病人文件夹
            new_case_folder = target_dir / case_folder.name
            new_case_folder.mkdir(parents=True, exist_ok=True)

            # 提前在这个新的病人文件夹里建好那 4 个子分类目录
            for sub_name in template_subdirs:
                (new_case_folder / sub_name).mkdir(parents=True, exist_ok=True)

            # 遍历源病人文件夹里的所有 mask 文件
            for file_path in case_folder.iterdir():
                if file_path.is_file():
                    # 如果该文件名在我们的模板字典里，就复制到对应的子目录
                    if file_path.name in file_mapping:
                        target_sub_folder_name = file_mapping[file_path.name]
                        target_file_path = new_case_folder / target_sub_folder_name / file_path.name

                        # copy2 会保留文件的元数据 (如创建时间等)
                        shutil.copy2(file_path, target_file_path)
                    else:
                        print(f"  [跳过] 发现未知文件 {file_path.name} (不在模板内) -> 位置: {case_folder.name}")

            processed_folders += 1

    print(f"\n全部处理完成！共处理了 {processed_folders} 个子目录。文件已保存至: {target_dir}")


if __name__ == "__main__":
    organize_dataset()