from matplotlib.transforms import Transform
from sympy import false, true
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision.utils import make_grid,save_image

torch.manual_seed(0)

BATCH_SIZE = 64

train_dataset = datasets.FashionMNIST(
    root = "./data",
    train= True,
    download= True,
    transform = ToTensor()
)

test_dataset = datasets.FashionMNIST(
    root = "./data",
    train = False,
    download = True,
    transform = ToTensor()
)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size= BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size= BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


images,labels = next(iter(train_loader))

print("训练集样本数量:", len(train_dataset))
print("测试集样本数量:",len(test_dataset))
print("images.shape:",images.shape)
print("labels.shape:",labels.shape)
print("labels[:10]",labels[:10])


class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


for i in range(10):
    label_id = labels[i]
    print(f"label = {label_id}, class = {class_names[label_id]}")

sample_images = images[:16]
grid = make_grid(sample_images,nrow=4,padding = 2)

save_image(grid,"fashionmnist_samples.png")
print("\n已保存样本图:fashionmnist_samples.png")