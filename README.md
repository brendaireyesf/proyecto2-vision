# Proyecto 2: Clasificacion de Imagenes en CIFAR-10 con ResNet18

Clasificador de imagenes de 10 clases del dataset CIFAR-10 usando Transfer Learning con ResNet18 preentrenado en PyTorch.

## Entorno y Hardware
- Sistema: Ubuntu 22.04 LTS (WSL2)
- GPU: NVIDIA GeForce RTX 4050 (CUDA)
- Framework: PyTorch y torchvision

## Estructura del proyecto
- src/explore_data.py: exploracion del dataset CIFAR-10 y generacion de cuadricula de muestras.
- src/train.py: entrenamiento durante 5 epocas (45,000 train / 5,000 val) y guardado del mejor modelo.
- src/evaluate.py: evaluacion del modelo en el conjunto de prueba (10,000 imagenes) por clase y global.

## Como ejecutarlo
Con el entorno virtual .venv activado dentro de proyecto2_vision:
1. python3 src/explore_data.py
2. python3 src/train.py
3. python3 src/evaluate.py

## Resultados y analisis
- Precision en conjunto de prueba (test): 79.67% tras 5 epocas.
- Al tratarse de imagenes pequenas (32x32 pixeles) y con cierto desenfoque, cerca del 80% en datos no vistos es una buena linea base inicial para validar el flujo de entrenamiento y evaluacion.

## Proximas mejoras
- Probar data augmentation (por ejemplo, recortes o volteos horizontales aleatorios) para mejorar la generalizacion.
- Entrenar por mas epocas y comparar distintos learning rates o descongelar capas gradualmente.
