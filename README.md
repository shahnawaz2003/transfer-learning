# 🧠 CIFAR-10 Image Classification — 88% Accuracy with ResNet18

A PyTorch implementation of image classification on the CIFAR-10 dataset, achieving **88% test accuracy** by upgrading from a basic CNN to a CIFAR-adapted ResNet18 with data augmentation and learning rate scheduling.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Overall Test Accuracy | **88%** |
| Training Epochs | 20 |
| Final Training Loss | ~0.19 |
| Optimizer | Adam (lr=0.001) |
| Device | CUDA (GPU) |

### Per-Class Accuracy

| Class | Accuracy |
|-------|----------|
| 🚢 Ship | 96.6% |
| 🚗 Car | 95.2% |
| 🚛 Truck | 92.6% |
| 🦌 Deer | 91.3% |
| 🐸 Frog | 90.6% |
| 🐴 Horse | 90.5% |
| ✈️ Plane | 87.5% |
| 🐦 Bird | 87.7% |
| 🐕 Dog | 85.9% |
| 🐱 Cat | 70.4% |

---

## 🏗️ Model Architecture

Uses **ResNet18** from `torchvision.models`, with 3 key modifications to make it suitable for CIFAR-10's small 32×32 images:

```
Original ResNet18 (ImageNet)          Modified ResNet18 (CIFAR-10)
────────────────────────────          ────────────────────────────
conv1: kernel=7, stride=2     →       conv1: kernel=3, stride=1   ✅ preserves resolution
maxpool (112→56)              →       nn.Identity()               ✅ no early downsampling
fc: 512 → 1000                →       fc: 512 → 10                ✅ 10 classes only
```

### Why these changes matter

**Problem 1 — conv1:** The original 7×7 conv with stride=2 halves a 32×32 image to 16×16 immediately — losing critical spatial detail for small images. The 3×3/stride=1 version keeps the full resolution.

**Problem 2 — MaxPool:** Designed to halve 112×112 → 56×56 on ImageNet. On CIFAR-10 it would shrink an already-small feature map way too early.

**Problem 3 — FC layer:** ImageNet has 1000 classes; CIFAR-10 only has 10.

### Full architecture flow

```
Input (3, 32, 32)
      ↓
conv1 → BN → ReLU          [modified: kernel=3, stride=1]
      ↓
Layer1: [ResBlock, ResBlock]   64 channels
      ↓
Layer2: [ResBlock, ResBlock]   128 channels
      ↓
Layer3: [ResBlock, ResBlock]   256 channels
      ↓
Layer4: [ResBlock, ResBlock]   512 channels
      ↓
AdaptiveAvgPool2d(1,1)
      ↓
FC: 512 → 10
      ↓
Output (10 class logits)
```

---

## 🗂️ Dataset

**CIFAR-10** — 60,000 color images (32×32) across 10 classes.

- Training set: 50,000 images
- Test set: 10,000 images
- Classes: plane, car, bird, cat, deer, dog, frog, horse, ship, truck

Downloaded automatically via `torchvision.datasets.CIFAR10`.

---

## ⚙️ Training Configuration

### Data Augmentation

```python
transforms.Compose([
    transforms.RandomHorizontalFlip(),       # 50% chance — position invariance
    transforms.RandomCrop(32, padding=4),    # cheap regularization
    transforms.ColorJitter(brightness=0.2),  # lighting robustness
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
```

### Optimizer & Scheduler

```python
optimizer = optim.Adam(net.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
criterion = nn.CrossEntropyLoss()
```

The StepLR scheduler decays the learning rate by 10× at epoch 10, helping the model converge smoothly without overshooting in later epochs.

### Training Loss Progression

| Epoch | Approx. Loss |
|-------|-------------|
| 1 | 2.10 → 1.27 |
| 5 | 0.59 → 0.54 |
| 10 | 0.35 → 0.36 |
| 15 | 0.25 → 0.27 |
| 20 | 0.19 → 0.20 |

---

## 🚀 Getting Started

### Requirements

```
torch
torchvision
matplotlib
numpy
Pillow
```

Install with:

```bash
pip install torch torchvision matplotlib numpy Pillow
```

### Run in Google Colab

This notebook is designed to run on **Google Colab** with GPU acceleration.

1. Open the notebook in Colab
2. Set runtime to **GPU**: `Runtime → Change runtime type → T4 GPU`
3. Run all cells — dataset downloads automatically

### Predict on Your Own Image

```python
from PIL import Image

def predict(image_path):
    image = Image.open(image_path)
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = net(image)
        probabilities = F.softmax(output, dim=1)[0] * 100
        _, predicted = torch.max(output, 1)

    print(f'Prediction: {classes[predicted[0]]}')
    print(f'Confidence: {probabilities[predicted[0]]:.1f}%')

predict("your-image.jpg")
```

---

## 💡 Key Takeaways

1. **Architecture choice alone isn't enough** — you must adapt the architecture to your data's resolution. ResNet18 out-of-the-box would perform significantly worse on 32×32 images.

2. **Data augmentation is free regularization** — RandomCrop and RandomHorizontalFlip prevent overfitting without needing more data.

3. **LR scheduling matters** — Without StepLR, the model oscillates in later epochs. Decaying the LR at epoch 10 is what smooths the final convergence.

4. **Device placement is critical** — All tensors (inputs, labels) must be on the same device as the model. Missing `.to(device)` calls during evaluation is a common bug.

---

## 📁 File Structure

```
📦 cifar10-resnet18/
├── CNN_CIFAR_10_ACC_88_.ipynb   # Main training notebook
├── cifar_net.pth                # Saved model weights (generated after training)
├── data/                        # CIFAR-10 dataset (auto-downloaded)
└── README.md
```

---

## 🔭 Next Steps

- [ ] Try **ResNet34** or **EfficientNet-B0** for 90%+ accuracy
- [ ] Add **Dropout** layers to reduce overfitting on Cat/Dog classes
- [ ] Experiment with **CosineAnnealingLR** instead of StepLR
- [ ] Use **pretrained ImageNet weights** (transfer learning) for faster convergence
- [ ] Add a **confusion matrix** to visualize class-level errors

---

## 📚 References

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — He et al., 2015
- [PyTorch CIFAR-10 Tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)
- [torchvision.models.resnet18](https://pytorch.org/vision/stable/models/resnet.html)
