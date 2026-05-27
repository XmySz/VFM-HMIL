import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as T

# ======= 配置与内部导入 =======
import sys
# 确保在 SimMIM 根目录
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from models import build_model
from data import build_loader
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

def parse_option():
    parser = argparse.ArgumentParser('SimMIM pre-training visualization', add_help=False)
    parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file', )
    parser.add_argument("--opts", help="Modify config options by adding 'KEY VALUE' pairs. ", default=None, nargs='+')
    parser.add_argument('--batch-size', type=int, default=1, help="batch size for single GPU")
    parser.add_argument('--data-path', type=str, default='dummy', help='path to dataset')
    parser.add_argument('--resume', help='resume from checkpoint')
    parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
    parser.add_argument('--use-checkpoint', action='store_true', help="whether to use gradient checkpointing to save memory")
    parser.add_argument('--amp-opt-level', type=str, default='O0')
    parser.add_argument('--output', default='output', type=str, metavar='PATH')
    parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument("--local_rank", type=int, default=0, help='local rank for DistributedDataParallel')

    args = parser.parse_args()
    config = get_config(args)
    return args, config

def denormalize(img_tensor):
    """把模型跑完的 Normalized 张量转回可见图像 (C,H,W) -> (H,W,C) RGB数组"""
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(3, 1, 1).to(img_tensor.device)
    std = torch.tensor(IMAGENET_DEFAULT_STD).view(3, 1, 1).to(img_tensor.device)
    img_tensor = img_tensor * std + mean
    img_tensor = torch.clamp(img_tensor, 0, 1)
    img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
    return img_np

def main():
    # 避免启动多进程分布式
    os.environ['RANK'] = '0'
    os.environ['WORLD_SIZE'] = '1'
    os.environ['LOCAL_RANK'] = '0'

    args, config = parse_option()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    import tempfile
    import torch.distributed as dist
    if not dist.is_initialized():
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.dist')
        tmp.close()
        dist.init_process_group(backend='gloo', init_method=f'file:///{tmp.name.replace(os.sep, "/")}', world_size=1, rank=0)
    
    print("[1] Building model...")
    model = build_model(config, is_pretrain=True)
    model.to(device)
    model.eval()
    
    # 手动加载权重
    ckpt_path = r"output\simmim_pretrain\simmim_pretrain__swin_base__img192_window6__100ep\ckpt_epoch_99.pth"
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return
        
    print(f"[2] Loading checkpoint from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=False)
    print("Model loaded successfully.")

    # ===== 按四种骨头各挑一张 =====
    import pandas as pd
    import random
    from PIL import Image
    from data.data_simmim import MaskGenerator

    csv_path = r"D:\Data\Jmszxyy\骨松四分类\Dataset\Swin_MAE_Pretrain\swin_mae_metadata.csv"
    img_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\Swin_MAE_Pretrain\Patches"

    try:
        df = pd.read_csv(csv_path, encoding='utf-8', low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding='gbk', low_memory=False)

    bone_types = ["Scapula", "Clavicle", "Thoracic", "Rib"]
    bone_display = {
        "Scapula": "Scapula",
        "Clavicle": "Clavicle",
        "Thoracic": "Thoracic Vertebra",
        "Rib": "Rib",
    }

    # 图像预处理 (与 SimMIMTransform 一致, 但不做 RandomCrop/Flip 以保持可视化稳定)
    img_transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((config.DATA.IMG_SIZE, config.DATA.IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])

    # Mask 生成器
    if config.MODEL.TYPE == 'swin':
        model_patch_size = config.MODEL.SWIN.PATCH_SIZE
    elif config.MODEL.TYPE == 'vit':
        model_patch_size = config.MODEL.VIT.PATCH_SIZE
    else:
        raise NotImplementedError
    mask_gen = MaskGenerator(
        input_size=config.DATA.IMG_SIZE,
        mask_patch_size=config.DATA.MASK_PATCH_SIZE,
        model_patch_size=model_patch_size,
        mask_ratio=config.DATA.MASK_RATIO,
    )

    print("[3] Sampling one patch per bone type...")
    selected_imgs = []
    selected_masks = []
    selected_bones = []

    for bone in bone_types:
        sub_df = df[df['Dominant_Bone'] == bone]
        if len(sub_df) == 0:
            print(f"[WARN] No patches found for {bone}, skipping")
            continue
        row = sub_df.sample(1, random_state=random.randint(0, 99999)).iloc[0]
        img_name = str(row['Patch_ID'])
        if not img_name.endswith('.png'):
            img_name += '.png'
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            print(f"[WARN] Image not found: {img_path}, skipping")
            continue

        img_pil = Image.open(img_path)
        img_tensor = img_transform(img_pil)
        mask_np = mask_gen()
        mask_tensor = torch.tensor(mask_np, dtype=torch.float32)

        selected_imgs.append(img_tensor)
        selected_masks.append(mask_tensor)
        selected_bones.append(bone)
        print(f"  {bone}: {img_name}")

    n_samples = len(selected_imgs)
    if n_samples == 0:
        print("[FAIL] No images loaded")
        return

    imgs = torch.stack(selected_imgs).to(device)     # (N, 3, H, W)
    masks = torch.stack(selected_masks).to(device)    # (N, H/patch, W/patch)

    print(f"[4] Running inference ({n_samples} images)...")
    with torch.no_grad():
        z = model.encoder(imgs, masks)
        x_rec = model.decoder(z)

    # Mask 插值到像素级
    masks_pixel = masks.repeat_interleave(model.patch_size, 1).repeat_interleave(model.patch_size, 2).unsqueeze(1).contiguous()

    # ===== 3 行 × 4 列 (转置): 行=图像类型, 列=骨头类型 =====
    row_labels = ['Original Image', 'Masked Image', 'Reconstructed Output']
    fig, axes = plt.subplots(3, n_samples, figsize=(5 * n_samples, 15))
    if n_samples == 1:
        axes = axes.reshape(-1, 1)

    # 预处理所有图像
    all_images = []
    for i in range(n_samples):
        img_original = denormalize(imgs[i])
        mask_pixel_np = masks_pixel[i].repeat(3, 1, 1).cpu().numpy().transpose(1, 2, 0)
        img_masked = img_original * (1 - mask_pixel_np) + 0.5 * mask_pixel_np
        img_recon_full = denormalize(x_rec[i])
        img_final_blend = img_original * (1 - mask_pixel_np) + img_recon_full * mask_pixel_np
        all_images.append((img_original, img_masked, img_final_blend))

    for i in range(n_samples):
        axes[0, i].imshow(all_images[i][0])
        axes[1, i].imshow(all_images[i][1])
        axes[2, i].imshow(all_images[i][2])

        # 列标题: 骨头名称
        axes[0, i].set_title(bone_display[selected_bones[i]], fontsize=18, fontweight='bold', pad=12)

        for r in range(3):
            axes[r, i].axis('off')

    # 在每行左侧添加图像类型标签
    for r in range(3):
        bbox = axes[r, 0].get_position()
        fig.text(0.02, (bbox.y0 + bbox.y1) / 2, row_labels[r],
                 fontsize=16, fontweight='bold', ha='center', va='center', rotation=90)

    out_file = 'simmim_reconstruction_4bones.png'
    plt.tight_layout(rect=[0.08, 0, 1, 1])  # 左侧留出空间给行标签
    plt.savefig(out_file, dpi=200)
    plt.savefig(out_file.replace('.png', '.pdf'), dpi=300)
    print(f"[5] Saved: {os.path.abspath(out_file)}")

if __name__ == '__main__':
    main()
