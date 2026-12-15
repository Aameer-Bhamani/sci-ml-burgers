import torch
# x = torch.tensor(2.0, requires_grad=True)
# w = torch.tensor(3.0, requires_grad=True)
# b = torch.tensor(1.0, requires_grad=True)

# y = w*x + b
# L = (y - 5.0)**2
# L.backward()
# print(w.grad, b.grad, x.grad)   # check by hand

# x = torch.linspace(0, 1, 5, dtype=torch.float64, requires_grad=True)
# print(x)
# u = torch.sin(2*torch.pi*x)
# du  = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
# d2u = torch.autograd.grad(du.sum(), x)[0]

# print(d2u/(4*torch.pi*torch.pi), u)

class MLP(torch.nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, width), torch.nn.Tanh(),
            torch.nn.Linear(width, width), torch.nn.Tanh(),
            torch.nn.Linear(width, 1))
    def forward(self, x):
        return self.net(x)

model = MLP()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
x = torch.linspace(0, 1, 64).reshape(-1, 1)
y = torch.sin(2*torch.pi*x)
for epoch in range(2000):
    opt.zero_grad()
    loss = ((model(x) - y)**2).mean()
    loss.backward()
    opt.step()
