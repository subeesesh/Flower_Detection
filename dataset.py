from torchvision import transforms
from torchvision.datasets import ImageFolder

transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset=ImageFolder(root='./flower102_processed/train',transform=transform)
val_dataset=ImageFolder(root='./flower102_processed/val',transform=transform)
test_dataset=ImageFolder(root='./flower102_processed/test',transform=transform)

if __name__=="__main__":
    print("Training Samples:", len(train_dataset))
    print("Validation Samples:", len(val_dataset))
    print("Test Samples:", len(test_dataset))
    print("Number of Classes:", len(train_dataset.classes))
