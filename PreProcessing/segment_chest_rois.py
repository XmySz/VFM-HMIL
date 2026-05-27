# !D:\Softwares\miniconda3\envs\cxas\python.exe
import argparse
import logging
import os
from pathlib import Path
import torch

# Register argparse.Namespace for backward compatibility
torch.serialization.add_safe_globals([argparse.Namespace])

# Set HOME environment variable on Windows if missing
if 'HOME' not in os.environ:
    os.environ['HOME'] = os.environ.get('USERPROFILE', 'C:\\')

from cxas import CXAS

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def main() -> None:
    """Main entry point for the script."""
    # Configure parameters programmatically (avoid CLI arguments)
    config = {
        "input_path": r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered",  # 待测数据路径（文件或文件夹）
        "output_dir": r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered_seg",                            # 输出保存路径
        "output_type": "png",                                                      # 保存的分割结果格式 (json, npy, npz, jpg, png, dicom-seg)
        "gpus": "0",                                                               # 指定 GPU 或 CPU
        "model": "UNet_ResNet50_default"                                           # 推理使用的模型版本
    }

    model = CXAS(model_name=config["model"], gpus=config["gpus"])

    input_path = Path(config["input_path"])
    output_directory = Path(config["output_dir"])

    if input_path.is_dir():
        logging.info(f"Processing directory: {input_path}...")
        # Process files individually to ensure correct output directory mapping
        file_types = {".jpg", ".png", ".dcm"}
        files = [p for p in input_path.iterdir() if p.suffix.lower() in file_types]
        
        for idx, file in enumerate(files, 1):
            logging.info(f"[{idx}/{len(files)}] Processing file: {file.name}...")
            model.process_file(
                filename=str(file).replace("\\", "/"),
                output_directory=str(output_directory).replace("\\", "/"),
                create=True,
                do_store=True,
                storage_type=config["output_type"],
            )
            
        logging.info(f"Directory segmentation completed. All {len(files)} files stored in: {output_directory}")

    elif input_path.is_file():
        logging.info(f"Processing file: {input_path}...")
        model.process_file(
            filename=str(input_path).replace("\\", "/"),
            output_directory=str(output_directory).replace("\\", "/"),
            create=True,
            do_store=True,
            storage_type=config["output_type"],
        )
        logging.info(f"Segmentation completed. Results stored in: {output_directory}")

    else:
        logging.error(f"{input_path} is neither a file nor a directory.")
        raise FileNotFoundError(f"{input_path} is neither a file nor a directory.")


if __name__ == "__main__":
    main()