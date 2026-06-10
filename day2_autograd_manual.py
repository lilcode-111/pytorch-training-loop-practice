import torch

torch.manual_seed(0)

x = torch.linspace(-5,5,100).reshape(-1,1)
y=2*x+1

w=torch.randn(1,requires_grad=True)   
b=torch.randn(1,requires_grad=True)

lr=0.05
epochs = 200

for epoch in range(epochs):
    y_pred = w*x+b

    #MSE loss
    loss = ((y_pred-y)**2).mean()

    loss.backward()

    w_grad = w.grad
    b_grad = b.grad
    
    if w_grad is not None and b_grad is not None:
        with torch.no_grad():
            w -= lr*w_grad
            b -= lr*b_grad

            w_grad.zero_()
            b_grad.zero_()

    if (epoch+1)%20 == 0:
        print(
            f"Epoch {epoch+1:03d},"
            f"loss={loss.item():.6f}"
            f"w={w.item():.4f},b={b.item():.4f}"
        )  

print("Final")
print("w = ",w.item())
print("b = ",b.item())


