import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.braille.dataset import BrailleImageDataset
from src.braille.preprocess import get_train_transforms, get_eval_transforms
from src.braille.model import BrailleCNN


def train():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Hyperparameters
    batch_size = 32
    learning_rate = 1e-3
    num_epochs = 10

    # Dataset
    full_dataset = BrailleImageDataset(
        data_dir="data/braille_clean",
        transform=get_train_transforms()
    )

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size]
    )

    # Validation dataset should NOT use training transforms
    val_dataset.dataset.transform = get_eval_transforms()

    # DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    # Model
    model = BrailleCNN().to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)

        # Validation
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Loss: {avg_loss:.4f} "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

    # Save model
    torch.save(model.state_dict(), "models/braille_cnn.pth")
    print("Model saved to models/braille_cnn.pth")


if __name__ == "__main__":
    train()
