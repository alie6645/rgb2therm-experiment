import os
import torch
from torch.utils.data import Dataset
from torchvision.io import decode_image

class ExperimentDataset(Dataset):
    def __init__(self, therm_dir, rgb_dir, transform=None, target_transform=None):
        self.rgb_dir = rgb_dir
        self.therm_dir = therm_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return 151373 - 1443

    def __getitem__(self, idx):
        rgb_path = os.path.join(self.rgb_dir, str(idx + 1443) + ".jpg")
        therm_path = os.path.join(self.therm_dir, str(idx + 1443) +  ".jpg")
        rgbimage = decode_image(rgb_path)
        label = decode_image(therm_path)
        if self.transform:
            rgbimage = self.transform(rgbimage)
        if self.target_transform:
            label = self.target_transform(label, mode="GRAY")
        return rgbimage, label