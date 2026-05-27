import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class CXRBonePatchDataset(Dataset):
    def __init__(self, csv_file, img_dir):
        # 读取我们清洗好的那 63 万行干净数据
        try:
            self.patch_frame = pd.read_csv(csv_file, encoding='utf-8')
        except UnicodeDecodeError:
            print(f"Info: UTF-8 解码失败，采用 GBK 编码读取 {csv_file}")
            self.patch_frame = pd.read_csv(csv_file, encoding='gbk')
        
        self.img_dir = img_dir

        # 只保留空间级别的增强，颜色/张量转换交给 SimMIM 处理
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15)
        ])

    def __len__(self):
        return len(self.patch_frame)

    def __getitem__(self, idx):
        img_name = str(self.patch_frame.iloc[idx, 0])
        if not img_name.endswith('.png'):
            img_name += '.png'

        img_path = os.path.join(self.img_dir, img_name)

        # 转换为 RGB 以适配 Swin
        image = Image.open(img_path).convert('RGB')

        # 应用空间数据增强
        image = self.transform(image)

        # 返回 PIL Image，后续的 ToTensor 和 Mask 生成交给 SimMIM 官方代码
        return image
