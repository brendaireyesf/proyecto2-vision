import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Entrenando en:", device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        ),
    ])

    full_train = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=False, transform=transform
    )
    train_dataset, val_dataset = random_split(
        full_train, [45000, 5000], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=2)

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_acc = 0.0
    for epoch in range(1, 6):
        model.train()
        t_ok, t_n = 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            t_ok += (out.argmax(1) == y).sum().item()
            t_n += y.size(0)

        model.eval()
        v_ok, v_n = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                v_ok += (out.argmax(1) == y).sum().item()
                v_n += y.size(0)

        val_acc = v_ok / v_n
        print(f"Epoca {epoch}/5 | Train Acc: {t_ok/t_n:.4f} | Val Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "models/resnet18_cifar10.pth")


if __name__ == "__main__":
    main()
