from numpy import reshape
import torch

a=torch.tensor([[1.0,2.0],[3.0,4.0]])
b=torch.ones_like(a)
c=torch.zeros_like(a)

print("a =")
print(a)

print("b =")
print(b)

print("c =")
print(c)

# 2. 查看 tensor 的基本属性
print("shape:", a.shape)
print("dtype:", a.dtype)
print("device:", a.device)


print("a+b = ")
print(a+b)

print("a*b = ")
print(a*b)

print("a@b = ")
print(a@b)

print("a[0] = ")
print(a[0])

print("a[:,1] = ")
print(a[:,1])

x=torch.arange(12)
print("x = ")
print(x)

x2 = x.reshape(3,4)
print("x2 =")
print(x2)

device = "cpu"
a = a.to(device)
print("a device after to(device):", a.device)