import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from tqdm import tqdm

device = "cpu"
print("Using device:",device)

BATCH_SIZE = 64
EPOCHS = 5
LR = 1e-3

transform = transforms.ToTensor()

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


def evaluate(model,data_loader,device):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images,labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            preds = torch.argmax(logits,dim = 1)

            correct += (preds==labels).sum().item()
            total += labels.size(0)

    acc = correct/total
    return acc


model = MLP().to(device)

optimizer = optim.Adam(model.parameters(),lr=LR)
criterion = nn.CrossEntropyLoss()

log_file = "train_log.csv"

with open (log_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch","train_loss","test_acc"])

for epoch in range(EPOCHS):
    model.train()

    total_loss = 0.0

    for images,labels in tqdm(train_loader,desc =f"Epoch{epoch+1}/{EPOCHS}"):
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
    test_acc = evaluate(model,test_loader,device)
    print(f"Epoch{epoch+1}/{EPOCHS},Loss:{avg_loss:.4f}, ",f"Test Acc: {test_acc:.4f}")
    
    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch + 1, avg_loss, test_acc])

torch.save(model.state_dict(),"fashion_mlp.pth")
print("Model saved to fashion_mlp.pth")

loaded_model = MLP().to(device)
loaded_model.load_state_dict(
    torch.load("fashion_mlp.pth",map_location=device)
)

loaded_acc = evaluate(loaded_model,test_loader,device)
print(f"Loaded model test acc: {loaded_acc:.4f}")
