import os
import argparse
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from SimMIM.config import get_config
from SimMIM.models import build_model as build_simmim_model
from Models.dataset import BonePatchDataset

def get_args():
    parser = argparse.ArgumentParser("Offline Feature Extraction")
    parser.add_argument('--cfg', type=str, default=r"SimMIM/configs/swin_base__100ep/simmim_pretrain__swin_base__img192_window6__100ep.yaml")
    parser.add_argument('--opts', default=None, nargs='+')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--data-path', type=str)
    parser.add_argument('--pretrained', type=str)
    parser.add_argument('--resume', type=str)
    parser.add_argument('--accumulation-steps', type=int)
    parser.add_argument('--use-checkpoint', action='store_true')
    parser.add_argument('--amp-opt-level', type=str, default='O1')
    parser.add_argument('--output', default='output', type=str)
    parser.add_argument('--tag', type=str)
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--throughput', action='store_true')
    parser.add_argument("--local_rank", type=int, default=0)
    return parser.parse_args()

@torch.no_grad()
def main():
    args = get_args()
    config = get_config(args)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] 启动离线特征提取，使用硬件: {device}")
    
    # 1. Build SimMIM Swin Encoder
    print("[*] Loading SimMIM backbone and parameters...")
    encoder = build_simmim_model(config, is_pretrain=False)
    ckpt_path = r"SimMIM/output/simmim_pretrain/simmim_pretrain__swin_base__img192_window6__100ep/ckpt_epoch_99.pth"
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    checkpoint_model = checkpoint['model']
    if any([True if 'encoder.' in k else False for k in checkpoint_model.keys()]):
        checkpoint_model = {k.replace('encoder.', ''): v for k, v in checkpoint_model.items() if k.startswith('encoder.')}
    encoder.load_state_dict(checkpoint_model, strict=False)
    encoder.to(device)
    encoder.eval() # 推断模式
    
    # 2. 从已有目录抓取所有原图与患者标号
    img_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered"
    mask_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\Filtered_seg_combine"
    
    image_files = [f for f in os.listdir(img_dir) if f.endswith(".png")]
    image_names = [f.replace(".png", "") for f in image_files]
    labels = [0] * len(image_names) # 假标签，提特征不需要
    
    dataset = BonePatchDataset(
        image_names=image_names, img_dir=img_dir, mask_dir=mask_dir, labels=labels, patch_size=192, stride=128
    )
    # Batch size must be 1 to save individual patient features
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    
    save_dir = r"D:\Data\Jmszxyy\骨松四分类\Dataset\江门市中心医院\OfflineFeatures_1"
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"[*] 即将遍历 {len(image_names)} 例患者进行超大规模的特征压缩，进度条已开启...")
    pbar = tqdm(dataloader)
    
    # 开始抽取
    for i, (bones_dict, _) in enumerate(pbar):
        patient_id = image_names[i]
        save_path = os.path.join(save_dir, f"{patient_id}.pt")
        
        # 做了安全机制：如果之前提取过了就不再提了（支持断点续传）
        if os.path.exists(save_path):
            continue
            
        feature_dict = {}
        for bone_name, tensor in bones_dict.items():
            # tensor: [1, N_patches, 3, 192, 192]
            tensor = tensor.to(device)
            B, N, C, H, W = tensor.shape
            
            # [N, 3, 192, 192]
            flat_tensor = tensor.view(B * N, C, H, W)
            
            # 喂给大模型提取！[N, 3, 192, 192] -> [N, 1024]
            feats = encoder.forward_features(flat_tensor)
            
            # 将这个缩小了数万倍的一维骨头浓缩序列重新打包 (去掉了第一维 batch)
            feature_dict[bone_name] = feats.cpu()
            
        # Save feature dictionary to disk for offline training
        torch.save(feature_dict, save_path)
        pbar.set_postfix({'Saved': patient_id})

if __name__ == "__main__":
    main()
