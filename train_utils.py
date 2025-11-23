"""
Training and Evaluation Utilities
Modularized from train_model_pytorch_optimized.py
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import time

# Device should be passed in from main script

def train_pytorch_model(X_train, y_train, X_val, y_val, trait_name, DEVICE, BATCH_SIZE, EPOCHS, PATIENCE):
    """Train a PyTorch model for a single trait."""
    from models import OptimizedPersonalityNet
    def clean_data(X, y):
        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        return X[mask], y[mask]
    X_train, y_train = clean_data(X_train, y_train)
    X_val, y_val = clean_data(X_val, y_val)
    if X_train.shape[0] == 0 or X_val.shape[0] == 0:
        print("[ERROR] No valid training/validation samples after cleaning!")
        return None, [], []
    input_size = X_train.shape[1]
    model = OptimizedPersonalityNet(
        input_size=input_size,
        hidden_sizes=[128, 64, 32],
        dropout=0.3
    ).to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train).to(DEVICE),
        torch.FloatTensor(y_train).to(DEVICE)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val).to(DEVICE),
        torch.FloatTensor(y_val).to(DEVICE)
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    best_model_state = None
    print(f"Training {trait_name} on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            if not np.isfinite(loss.item()):
                continue
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                if not np.isfinite(loss.item()):
                    continue
                val_loss += loss.item()
        train_loss /= max(1, len(train_loader))
        val_loss /= max(1, len(val_loader))
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        if val_loss < best_val_loss and np.isfinite(val_loss):
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
        if patience_counter >= PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    else:
        print("[WARNING] No valid model state to restore (all losses were NaN or inf)")
    return model, train_losses, val_losses

def evaluate_model(model, X, y, DEVICE):
    """Evaluate model and return predictions and metrics."""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X).to(DEVICE)
        predictions = model(X_tensor).cpu().numpy()
    mask = np.isfinite(predictions) & np.isfinite(y)
    predictions_clean = predictions[mask]
    y_clean = y[mask]
    if len(y_clean) == 0:
        print("[ERROR] No valid samples for evaluation (all predictions or targets are NaN/inf)")
        return predictions, np.nan, np.nan, np.nan
    mae = mean_absolute_error(y_clean, predictions_clean)
    rmse = np.sqrt(mean_squared_error(y_clean, predictions_clean))
    r2 = r2_score(y_clean, predictions_clean)
    return predictions, mae, rmse, r2
