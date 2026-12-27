import torch
import torchvision
from datasets import load_dataset
from torch.utils.data import Dataset
import matplotlib.pyplot as plt


transforms = torchvision.transforms.Compose(
    [
        torchvision.transforms.Resize(size = (96, 96)),
        torchvision.transforms.RandomResizedCrop(scale = (0.3, 1.0), size = (96, 96)),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean = (0.485,0.456,0.406),
                                         std  = (0.229, 0.224, 0.225))
    ]
)


class hf_Dataloader(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, transforms = None):
        super().__init__()

        self.hf_dataset = hf_dataset
        self.transforms = transforms

    def __len__(self): return len(self.hf_dataset)

    def __getitem__(self, idx: int):
        if self.transforms:
            return self.transforms(self.hf_dataset['image'][idx])
        return self.hf_dataset['image'][idx]
