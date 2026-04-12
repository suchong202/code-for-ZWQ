import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score

from data import AcupunctureSequenceDataset
from model import CascadedAcupunctureNAM

def train_cascaded_multitask_nam(excel_path, epochs=100, batch_size=32, lr=0.001, cls_boost=20.0, save_dir="model_weights"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    df = pd.read_excel(excel_path, header=None, engine='openpyxl')
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    data = df.values
    dataset_size = len(data)
    train_size = int(0.8 * dataset_size)
    val_size = dataset_size - train_size

    train_loader = DataLoader(AcupunctureSequenceDataset(data[:train_size]), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(AcupunctureSequenceDataset(data[train_size:]), batch_size=batch_size, shuffle=False)

    model = CascadedAcupunctureNAM(
        num_inputs=6, num_units=[64] * 6, num_subnets=2, num_classes=4
    ).to(device)

    criterion_reg = nn.MSELoss()
    criterion_cls = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    alpha = 1.0
    beta = 1.0 * cls_boost

    history = {'train_total': [], 'train_reg': [], 'train_cls': [], 'val_total': [], 'val_reg': [], 'val_cls': []}

    best_val_loss = float('inf')
    best_model_weights = copy.deepcopy(model.state_dict())
    best_model_path = os.path.join(save_dir, 'best_acupuncture_nam.pth')

    for epoch in range(epochs):
        model.train()
        train_loss, train_reg_loss, train_cls_loss = 0.0, 0.0, 0.0

        for batch_X, batch_y_reg, batch_y_cls in train_loader:
            batch_X, batch_y_reg, batch_y_cls = batch_X.to(device), batch_y_reg.to(device), batch_y_cls.to(device)

            optimizer.zero_grad()
            pred_reg, pred_cls_logits = model(batch_X)

            loss_reg = criterion_reg(pred_reg, batch_y_reg)
            loss_cls = criterion_cls(pred_cls_logits, batch_y_cls)
            loss = alpha * loss_reg + beta * loss_cls

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_X.size(0)
            train_reg_loss += loss_reg.item() * batch_X.size(0)
            train_cls_loss += loss_cls.item() * batch_X.size(0)

        history['train_total'].append(train_loss / train_size)
        history['train_reg'].append(train_reg_loss / train_size)
        history['train_cls'].append(train_cls_loss / train_size)

        model.eval()
        val_loss, val_reg_loss, val_cls_loss = 0.0, 0.0, 0.0
        all_pred_reg, all_true_reg, all_pred_cls, all_true_cls = [], [], [], []

        with torch.no_grad():
            for batch_X, batch_y_reg, batch_y_cls in val_loader:
                batch_X, batch_y_reg, batch_y_cls = batch_X.to(device), batch_y_reg.to(device), batch_y_cls.to(device)
                pred_reg, pred_cls_logits = model(batch_X)

                loss_reg = criterion_reg(pred_reg, batch_y_reg)
                loss_cls = criterion_cls(pred_cls_logits, batch_y_cls)
                loss = alpha * loss_reg + beta * loss_cls

                val_loss += loss.item() * batch_X.size(0)
                val_reg_loss += loss_reg.item() * batch_X.size(0)
                val_cls_loss += loss_cls.item() * batch_X.size(0)

                all_pred_reg.extend(pred_reg.cpu().numpy().flatten())
                all_true_reg.extend(batch_y_reg.cpu().numpy().flatten())

                pred_classes = torch.argmax(pred_cls_logits, dim=1)
                all_pred_cls.extend(pred_classes.cpu().numpy())
                all_true_cls.extend(batch_y_cls.cpu().numpy())

        avg_val_loss = val_loss / val_size
        avg_val_reg_loss = val_reg_loss / val_size
        avg_val_cls_loss = val_cls_loss / val_size

        history['val_total'].append(avg_val_loss)
        history['val_reg'].append(avg_val_reg_loss)
        history['val_cls'].append(avg_val_cls_loss)

        val_mae = mean_absolute_error(all_true_reg, all_pred_reg)
        val_mse = mean_squared_error(all_true_reg, all_pred_reg)
        val_r2 = r2_score(all_true_reg, all_pred_reg)
        val_acc = accuracy_score(all_true_cls, all_pred_cls)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            torch.save(best_model_weights, best_model_path)
            is_best = "★ (Best)"
        else:
            is_best = ""

        sum_loss = avg_val_reg_loss + avg_val_cls_loss
        if sum_loss > 0:
            alpha = 2.0 * (avg_val_cls_loss / sum_loss)
            beta = 2.0 * (avg_val_reg_loss / sum_loss) * cls_boost

        print(f"Epoch [{epoch + 1}/{epochs}] {is_best}")
        print(f"  [Loss] Total: {(train_loss / train_size):.4f} (Train) -> {avg_val_loss:.4f} (Val)")
        print(f"  [Reg ] MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | R2: {val_r2:.4f}")
        print(f"  [Cls ] Accuracy: {val_acc * 100:.2f}%")
        print(f"  [Weights updated] Alpha(Reg): {alpha:.4f}, Beta(Cls): {beta:.4f}\n")

        if (epoch + 1) % 50 == 0:
            torch.save(model.state_dict(), os.path.join(save_dir, f'epoch_{epoch + 1}_acupuncture_nam.pth'))

    print(f"Training Complete! Best Validation Total Loss: {best_val_loss:.4f}")
    model.load_state_dict(best_model_weights)
    return model

if __name__ == "__main__":
    EXCEL_DATA_PATH = ""
    SAVE_DIR_PATH = ""

    trained_model = train_cascaded_multitask_nam(
        excel_path=EXCEL_DATA_PATH,
        epochs=100,
        batch_size=32,
        lr=0.005,
        cls_boost=20.0,
        save_dir=SAVE_DIR_PATH
    )