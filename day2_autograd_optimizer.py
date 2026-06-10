import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(0)

x = torch.linspace(-5,5,100).reshape(-1,1)
y = 2*x +1

model = nn.Linear(1,1)   #线性变换

criterion = nn.MSELoss()

optimizer = optim.SGD(model.parameters(),lr=0.05)

epochs = 200

for epoch in range(epochs):
    y_pred = model(x)

    loss = criterion(y_pred,y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch+1)%20 == 0:
        weight = model.weight.item()
        bias = model.bias.item()
        print(
            f"Epoch {epoch+1:03d}, "
            f"loss = {loss.item():.6f},"
            f"w={weight:.4f},b={bias:.4f}"
        )
print("Final:")
print("weight =", model.weight.item())
print("bias =", model.bias.item())
