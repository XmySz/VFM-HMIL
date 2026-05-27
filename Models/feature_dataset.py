import os
import torch
from torch.utils.data import Dataset

class OfflineFeatureDataset(Dataset):
    def __init__(self, image_names, feature_dir, labels):
        self.image_names = image_names
        self.feature_dir = feature_dir
        self.labels = labels

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        patient_id = self.image_names[idx]
        label = self.labels[idx]
        
        feature_path = os.path.join(self.feature_dir, f"{patient_id}.pt")
        
        if os.path.exists(feature_path):
            features_dict = torch.load(feature_path, map_location='cpu', weights_only=False)
            return features_dict, label
        else:
            dummy = {
                "scapula": torch.zeros(80, 1024),
                "clavicle": torch.zeros(28, 1024),
                "ribs": torch.zeros(216, 1024),
                "spine": torch.zeros(51, 1024)
            }
            return dummy, label
