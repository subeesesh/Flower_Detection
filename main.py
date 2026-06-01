import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import train_dataset, val_dataset, test_dataset

train_loader=DataLoader(
    train_dataset, 
    batch_size=32, 
    shuffle=True,
    num_workers=2,
    pin_memory=True
    )
val_loader=DataLoader(
    val_dataset, 
    batch_size=32, 
    shuffle=False,
    num_workers=2,
    pin_memory=True
)
test_loader=DataLoader(
    test_dataset, 
    batch_size=32, 
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

class FlowerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128,256,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1,1))
        )

        self.classifier=nn.Sequential(
            nn.Flatten(),
            nn.Linear(256*1*1,512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512,102)
        )

    def forward(self,x):
        x=self.features(x)
        x=self.classifier(x)
        return x

def evaluate(model,test_loader,device):
    model.eval()
    correct=0
    total=0
    with torch.no_grad():
        for data,target in test_loader:
            data,target=data.to(device),target.to(device)
            outputs=model(data)
            _,predicted=torch.max(outputs,1)
            total+=target.size(0)
            correct+=predicted.eq(target).sum().item()
    accuracy=100*correct/total
    return accuracy

def train_model(model,train_loader,val_loader,loss_function,optimizer,device,epochs=10):
    best_val_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss=0.0
        correct=0
        total=0
        for batch_idx,(data,target) in enumerate(train_loader):
            data,target=data.to(device),target.to(device)
            optimizer.zero_grad()
            outputs=model(data)
            loss=loss_function(outputs,target)
            loss.backward()
            optimizer.step()
            running_loss+=loss.item()
            _,predicted=torch.max(outputs,1)
            total+=target.size(0)
            correct+=predicted.eq(target).sum().item()

        train_acc=100 * correct/total
        avg_loss=running_loss/len(train_loader)
        val_acc= evaluate(model,val_loader,device)

        print(
            f"Epoch [{epoch+1}/{epochs}] | "
            f"Loss: {avg_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )

        if val_acc>best_val_acc:
            best_val_acc=val_acc
            torch.save(
                model.state_dict(),
                "best_flower_model.pth"
            )
            print(
                f"Best model saved "
                f"(Val Acc: {val_acc:.2f}%)"
            )

    print(
        f"\nTraining Complete!"
        f"\nBest Validation Accuracy: "
        f"{best_val_acc:.2f}%"
    )

if __name__=="__main__":

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)
    model=FlowerClassifier().to(device)

    loss_function=nn.CrossEntropyLoss()
    optimizer=optim.Adam(model.parameters(),lr=0.001)

    train_model(model,train_loader,val_loader,loss_function,optimizer,device,3)
    
    model.load_state_dict(torch.load("best_flower_model.pth",map_location=device,weight_only=True))
    acc=evaluate(model,test_loader,device)
    print(f"Final Test Accuracy: {acc:.2f}%")