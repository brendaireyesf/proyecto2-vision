import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as transforms

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)

print("Imágenes de entrenamiento:", len(train_dataset))
print("Imágenes de prueba:", len(test_dataset))
print("Clases:", train_dataset.classes)

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    img, label = train_dataset[i]
    # Cambiar de (Canales, Alto, Ancho) a (Alto, Ancho, Canales) para matplotlib
    ax.imshow(img.permute(1, 2, 0))
    ax.set_title(train_dataset.classes[label])
    ax.axis("off")

plt.tight_layout()
plt.savefig("data/muestras_cifar10.png", dpi=150)
print("Imagen guardada en data/muestras_cifar10.png")
