# Proyecto 2: Clasificación de Imágenes en CIFAR-10 con ResNet18

Clasificador de imágenes de 10 clases utilizando **Transfer Learning** con `ResNet18` preentrenado en PyTorch.

## Entorno y Hardware
- **Sistema:** Ubuntu 22.04 LTS (WSL2)
- **GPU:** NVIDIA GeForce RTX 4050 (CUDA)
- **Framework:** PyTorch y `torchvision`

## Estructura del proyecto
- `src/explore_data.py`: exploración del dataset CIFAR-10 y generación de cuadrícula de muestras.
- `src/train.py`: entrenamiento durante 5 épocas (45,000 train / 5,000 val) y guardado del mejor modelo.
- `src/evaluate.py`: evaluación del modelo en el conjunto de prueba (10,000 imágenes) por clase y global.

## Resultados
- **Precisión en conjunto de prueba (test):** **79.67%** tras 5 épocas.
