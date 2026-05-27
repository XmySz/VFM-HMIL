import os
import torch
import numpy as np
from torch.utils.data import Dataset
import cv2
import torchvision.transforms as transforms

class BonePatchDataset(Dataset):
    def __init__(self, image_names, img_dir, mask_dir, labels, patch_size=192, stride=128):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.image_names = image_names
        self.labels = labels
        self.patch_size = patch_size
        
        self.target_shapes = {
            "scapula": (739, 1162),   
            "clavicle": (986, 444),
            "ribs": (952, 2419),
            "spine": (575, 2245)
        }
        
        self.mask_rel_paths = {
            "scapula": r"01肩胛骨\scapulas.png",
            "clavicle": r"02锁骨\clavicles.png",
            "ribs": r"03肋骨\combined_ribs_full.png",
            "spine": r"04胸椎\thoracic spine.png"
        }
        
        # 2. 【核心】预先计算好四种骨头在标准尺寸下，能够切出多少个稳定的 Patch 并记录左上角坐标
        self.crop_coords = {}
        for bone, (W, H) in self.target_shapes.items():
            self.crop_coords[bone] = self._get_sliding_window_coords(W, H, patch_size, stride)
            # 例如你可以打印看看：print(f"{bone} 可以固定切出 {len(self.crop_coords[bone])} 个 patch")

    def _get_sliding_window_coords(self, W, H, p_size, stride):
        coords = []
        # 以步长滑动生成左上角坐标 (x, y)
        for y in range(0, H - p_size + 1, stride):
            for x in range(0, W - p_size + 1, stride):
                coords.append((x, y))
        return coords

    def _extract_patches_from_bone(self, bone_crop, target_w, target_h, bone_name):
        # (2) 将其 Resize 到标准外接矩形
        bone_standard = cv2.resize(bone_crop, (target_w, target_h))
        
        # (3) 滑窗切取
        patches = []
        for (cx, cy) in self.crop_coords[bone_name]:
            patch = bone_standard[cy:cy + self.patch_size, cx:cx + self.patch_size]
            # 转换通道 [H, W, C] -> [C, H, W] 并转为 Tensor
            patch_tensor = torch.from_numpy(patch).permute(2, 0, 1).float() / 255.0
            
            # ✅ 新增：正规的 ImageNet 标准化 (消除设备亮度偏差)
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            patch_tensor = normalize(patch_tensor)
            
            patches.append(patch_tensor)
            
        return torch.stack(patches, dim=0)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = os.path.join(self.img_dir, img_name + ".png")
        
        # 使用 imdecode 兼容中文路径
        img_data = np.fromfile(img_path, dtype=np.uint8)
        img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        label = self.labels[idx]
        
        all_bones_patches = {}
        
        for bone_name, (target_w, target_h) in self.target_shapes.items():
            mask_path = os.path.join(self.mask_dir, img_name, self.mask_rel_paths[bone_name])
            
            # 使用 imdecode 兼容中文路径读取 mask
            mask_data = np.fromfile(mask_path, dtype=np.uint8)
            mask = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
            
            if mask is None or img is None:
                # 容错：遇到损坏或缺失的图片/mask，返回全 0 张量
                num_patches = len(self.crop_coords[bone_name])
                if bone_name in ["scapula", "clavicle", "ribs"]:
                    num_patches *= 2
                all_bones_patches[bone_name] = torch.zeros((num_patches, 3, self.patch_size, self.patch_size))
                continue
            
            if bone_name in ["scapula", "clavicle", "ribs"]:
                W_mid = mask.shape[1] // 2
                
                # ----------------- 左侧 -----------------
                mask_L = mask[:, :W_mid]
                coords_L = cv2.findNonZero(mask_L)
                if coords_L is not None:
                    bx, by, bw, bh = cv2.boundingRect(coords_L)
                    bone_crop_L = img[by:by+bh, bx:bx+bw]
                else:
                    bone_crop_L = img[:, :W_mid] # 容错
                
                patches_L = self._extract_patches_from_bone(bone_crop_L, target_w, target_h, bone_name)

                # ----------------- 右侧 -----------------
                mask_R = mask[:, W_mid:]
                coords_R = cv2.findNonZero(mask_R)
                if coords_R is not None:
                    bx, by, bw, bh = cv2.boundingRect(coords_R)
                    # 由于我们在右侧寻找，原图截取时的 X 坐标需要加上 W_mid
                    bone_crop_R = img[by:by+bh, bx+W_mid : bx+W_mid+bw]
                else:
                    bone_crop_R = img[:, W_mid:] # 容错
                
                patches_R = self._extract_patches_from_bone(bone_crop_R, target_w, target_h, bone_name)
                
                # [左侧切片特征序列, 右侧切片特征序列] -> 在第 0 维度上堆叠拼接，Patch 数量加倍
                all_bones_patches[bone_name] = torch.cat([patches_L, patches_R], dim=0)

            else:
                # ----------------- 中央骨骼 (Spine) -----------------
                coords = cv2.findNonZero(mask)
                if coords is not None:
                    bx, by, bw, bh = cv2.boundingRect(coords)
                    bone_crop = img[by:by+bh, bx:bx+bw]
                else:
                    bone_crop = img # 容错
                
                all_bones_patches[bone_name] = self._extract_patches_from_bone(bone_crop, target_w, target_h, bone_name)
            
        return all_bones_patches, label

    def __len__(self):
        return len(self.image_names)
