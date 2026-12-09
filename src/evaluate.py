import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    test_ds = torchvision.datasets.CIFAR10('./data', train=False, download=False, transform=transform)
    test_dl = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=2)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.load_state_dict(torch.load('models/resnet18_cifar10.pth', map_location=device))
    model = model.to(device).eval()
    ok, total = 0, 0
    c_ok, c_tot = [0]*10, [0]*10
    with torch.no_grad():
        for x, y in test_dl:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            ok += (pred == y).sum().item()
            total += y.size(0)
            for l, p in zip(y, pred):
                c_tot[l.item()] += 1
                if l == p: c_ok[l.item()] += 1
    print(f'Test Acc: {ok/total*100:.2f}%')
    for i, name in enumerate(test_ds.classes):
        acc = c_ok[i]/c_tot[i]*100 if c_tot[i] else 0.0
        print(f'  {name}: {acc:.2f}%')

if __name__ == '__main__':
    main()
