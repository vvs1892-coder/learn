from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class AdvancedMNISTMLPList(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        ])

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        for layer in self.layers:
            x = layer(x)
        return x


def main():
    torch.manual_seed(42)
    model = AdvancedMNISTMLPList()

    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "data"
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform,
    )

    # Оба набора MNIST делятся на батчи по 100 без остатка.
    batch_size = 100
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 5
    train_losses = []
    train_accuracies = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100.0 * correct / total
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | Loss: {epoch_loss:.4f}, "
            f"Accuracy: {epoch_acc:.2f}%"
        )

    model.eval()
    test_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            test_loss += criterion(outputs, labels).item()
            all_preds.append(outputs.argmax(dim=1))
            all_labels.append(labels)

    predictions = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    correct = (predictions == labels).sum().item()
    total = labels.size(0)
    test_loss /= len(test_loader)
    test_accuracy = 100.0 * correct / total
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")

    epochs = range(1, num_epochs + 1)
    fig, (loss_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(12, 5))
    loss_ax.plot(epochs, train_losses, marker="o", color="tab:blue")
    loss_ax.set(title="Потери при обучении", xlabel="Эпоха", ylabel="Cross-entropy")
    accuracy_ax.plot(epochs, train_accuracies, marker="o", color="tab:green")
    accuracy_ax.set(title="Точность при обучении", xlabel="Эпоха", ylabel="Точность (%)")

    for ax in (loss_ax, accuracy_ax):
        ax.set_xticks(epochs)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    plot_path = script_dir / "mnist_mlp_training.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved: {plot_path}")


if __name__ == "__main__":
    main()
