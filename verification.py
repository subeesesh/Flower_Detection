from dataset import train_dataset
from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

images, labels = next(iter(train_loader))

print(images.shape)
print(labels.shape)

import matplotlib.pyplot as plt

images, labels = next(iter(train_loader))

fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, ax in enumerate(axes.flatten()):
    img = images[i].permute(1, 2, 0).numpy()

    ax.imshow(img)
    ax.set_title(f"Class {labels[i].item()+1}")
    ax.axis("off")

plt.tight_layout()
plt.show()