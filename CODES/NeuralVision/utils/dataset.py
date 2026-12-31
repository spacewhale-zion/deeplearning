from torchvision import datasets, transforms
import torch
from torch.utils.data import random_split,DataLoader
from pathlib import Path

transform=transforms.ToTensor()
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
train_dataset=datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
test_dataset=datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)

train_dataset,validation_dataset=random_split(train_dataset,[50000,10000],generator=torch.Generator().manual_seed(42))

BATCH_SIZE=64

train_loader=DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

image,label=train_dataset[0]



