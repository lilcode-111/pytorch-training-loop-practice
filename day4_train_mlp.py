import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from tqdm import tqdm


device = "cpu"
print("Using device:",device)

transform = transforms.ToTensor()

BATCH_SIZE = 64

train_dataset = datasets.FashionMNIST(
    root = "./data",
    train= True,
    download= True,
    transform = transform
)

test_dataset = datasets.FashionMNIST(
    root = "./data",
    train = False,
    download = True,
    transform = transform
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


class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28,256),
            nn.ReLU(),
            nn.Linear(256,128),
            nn.ReLU(),
            nn.Linear(128,10)
        )
    
    def forward(self,x):
        return self.net(x)

model = MLP().to(device)

optimizer = optim.Adam(model.parameters(),lr=1e-3)

epochs = 5

criterion = nn.CrossEntropyLoss()


for epoch in range(epochs):
    model.train()

    total_loss = 0.0

    for images,labels in tqdm(train_loader,desc =f"Epoch{epoch+1}/{epochs}"):
        images = images.to(device)
        labels = labels.to(device)

        #前向传播
        logits = model(images) 

        loss = criterion(logits,labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss+=loss.item()

    avg_loss = total_loss/len(train_loader)
    print(f"Epoch{epoch+1}/{epochs},Loss:{avg_loss:.4f}")

print("Training finished")





    
        




