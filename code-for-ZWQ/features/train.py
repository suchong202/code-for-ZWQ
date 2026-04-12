import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from unet_model import UNet
from dataset import UltrasoundDataset

def train_unet():
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 8
    NUM_EPOCHS = 50
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    TRAIN_IMG_DIR = "./data/train/images/"
    TRAIN_MASK_DIR = "./data/train/masks/"

    train_dataset = UltrasoundDataset(image_dir=TRAIN_IMG_DIR, mask_dir=TRAIN_MASK_DIR)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    model = UNet(in_channels=1, out_channels=1).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Starting training, device: {DEVICE}...")

    for epoch in range(NUM_EPOCHS):
        model.train()
        loop = tqdm(train_loader, leave=True)
        epoch_loss = 0

        for batch_idx, (data, targets) in enumerate(loop):
            data = data.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions = model(data)
            loss = criterion(predictions, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            loop.set_description(f"Epoch [{epoch + 1}/{NUM_EPOCHS}]")
            loop.set_postfix(loss=loss.item())

        print(f"Epoch {epoch + 1} average loss: {epoch_loss / len(train_loader):.4f}")

        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"unet_muscle_seg_epoch_{epoch + 1}.pth")
            print(f"--> Model saved to unet_muscle_seg_epoch_{epoch + 1}.pth")

if __name__ == "__main__":
    train_unet()