"""
Training and Evaluation Utilities
Modularized from train_model_pytorch_optimized.py
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, recall_score

class CCCLoss(nn.Module):
    """
    Concordance Correlation Coefficient Loss.
    CCC = 2*rho*std_x*std_y / (std_x^2 + std_y^2 + (mean_x - mean_y)^2)
    Loss = 1 - CCC
    """
    def __init__(self):
        super(CCCLoss, self).__init__()

    def forward(self, x, y):
        # x: prediction, y: target
        # Flatten if needed, though usually [Batch, 1] or [Batch]
        x = x.view(-1)
        y = y.view(-1)
        
        mean_x = torch.mean(x)
        mean_y = torch.mean(y)
        
        var_x = torch.var(x, unbiased=False)
        var_y = torch.var(y, unbiased=False)
        
        std_x = torch.std(x, unbiased=False)
        std_y = torch.std(y, unbiased=False)
        
        # Covariance
        vx = x - mean_x
        vy = y - mean_y
        covariance = torch.mean(vx * vy)
        
        # Pearson Correlation Coefficient
        rho = covariance / (std_x * std_y + 1e-8)
        
        # CCC
        numerator = 2 * rho * std_x * std_y
        denominator = var_x + var_y + (mean_x - mean_y)**2
        
        ccc = numerator / (denominator + 1e-8)
        
        return 1 - ccc
import time
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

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

def train_hybrid_model(train_dataset, val_dataset, trait_name, DEVICE, BATCH_SIZE, EPOCHS, PATIENCE, input_feature_size=1359):
    """Train a CRNN PyTorch model (ResNet-34 + LSTM + MLP) for a single trait."""
    from models import CRNNPersonalityNet
    
    # Create DataLoaders
    # num_workers=0 for safety on Mac/mps sometimes, but try 2 if possible. 
    # For now 0 to avoid multiprocessing issues in this environment.
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=0)
    
    model = CRNNPersonalityNet(
        input_feature_size=input_feature_size,
        hidden_sizes=[512, 128],
        dropout=0.3
    ).to(DEVICE)
    
    # criterion = torch.nn.MSELoss()
    criterion = CCCLoss()
    
    # ResNet parameters might need lower LR than MLP? 
    # For now, uniform LR.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4) # Lower LR for ResNet
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    best_model_state = None
    
    print(f"Training Hybrid Model for {trait_name} on {DEVICE}...")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for batch in train_loader:
            # Unpack batch
            x_spec = batch['spectrogram'].to(DEVICE)
            x_feat = batch['features'].to(DEVICE)
            y = batch['targets'].to(DEVICE)
            
            # We are training for ONE trait at a time in this loop structure?
            # Wait, the original code trained one model per trait.
            # But the HybridPersonalityNet outputs 5 traits!
            # If we want to train one model for ALL traits (Multi-task), we should change the loop.
            # The original code: `train_pytorch_model` took `y_train` which was 1D array for ONE trait.
            # But `HybridPersonalityNet` has `Output(5)`.
            
            # DECISION: We should train ONE model for ALL 5 traits simultaneously (Multi-task learning).
            # It's more efficient for the ResNet backbone.
            # So `y` should be [Batch, 5].
            
            optimizer.zero_grad()
            outputs = model(x_spec, x_feat) # [B, 5]
            
            # If we are training for all traits, y should be [B, 5].
            # In the original loop, it iterates over traits.
            # We need to refactor the main loop to train ONCE.
            
            loss = criterion(outputs, y)
            
            if not np.isfinite(loss.item()):
                continue
                
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x_spec = batch['spectrogram'].to(DEVICE)
                x_feat = batch['features'].to(DEVICE)
                y = batch['targets'].to(DEVICE)
                
                outputs = model(x_spec, x_feat)
                loss = criterion(outputs, y)
                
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
            
        if epoch % 5 == 0:
            print(f"  Epoch {epoch:3d}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
            
        if patience_counter >= PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break
            
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    else:
        print("[WARNING] No valid model state to restore")
        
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
    
    # Calculate CCC
    mean_true = np.mean(y_clean)
    mean_pred = np.mean(predictions_clean)
    var_true = np.var(y_clean)
    var_pred = np.var(predictions_clean)
    std_true = np.std(y_clean)
    std_pred = np.std(predictions_clean)
    covariance = np.mean((y_clean - mean_true) * (predictions_clean - mean_pred))
    rho = covariance / (std_true * std_pred + 1e-8)
    numerator = 2 * rho * std_true * std_pred
    denominator = var_true + var_pred + (mean_true - mean_pred)**2
    ccc = numerator / (denominator + 1e-8)
    
    # Calculate UA Recall (Binarized at 0.5 for metric only)
    # Class 0: Low (< 0.5), Class 1: High (>= 0.5)
    y_true_bin = (y_clean >= 0.5).astype(int)
    y_pred_bin = (predictions_clean >= 0.5).astype(int)
    
    # recall_score with average=None returns recall for each class
    # If a class is missing in y_true, it might warn/error or return 0. 
    # We handle this by checking unique classes or using labels=[0, 1]
    recalls = recall_score(y_true_bin, y_pred_bin, labels=[0, 1], average=None, zero_division=0)
    # recalls[0] is Recall Low, recalls[1] is Recall High
    ua_recall = np.mean(recalls)
    
    return predictions, mae, rmse, r2, ccc, ua_recall


def plot_training_history(train_losses, val_losses, trait_name, save_dir):
    """Plot and save training history."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title(f'Training History - {trait_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs(save_dir, exist_ok=True)
    filename = f'loss_{trait_name.replace(" ", "_").replace("(", "").replace(")", "")}.png'
    plt.savefig(os.path.join(save_dir, filename))
    plt.close()


def plot_predictions(y_true, y_pred, trait_name, save_dir):
    """Plot and save predicted vs actual scatter plot."""
    plt.figure(figsize=(10, 6))
    
    # Scatter plot
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.6)
    
    # Ideal line (x=y)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal Prediction')
    
    plt.title(f'Predictions vs Actual - {trait_name}')
    plt.xlabel('Actual Score')
    plt.ylabel('Predicted Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs(save_dir, exist_ok=True)
    filename = f'scatter_{trait_name.replace(" ", "_").replace("(", "").replace(")", "")}.png'
    plt.savefig(os.path.join(save_dir, filename))
    plt.close()


def save_results_csv(y_true, y_pred, trait_name, save_dir):
    """Save predictions and actuals to CSV."""
    df = pd.DataFrame({
        'Actual': y_true,
        'Predicted': y_pred
    })
    
    os.makedirs(save_dir, exist_ok=True)
    filename = f'results_{trait_name.replace(" ", "_").replace("(", "").replace(")", "")}.csv'
    df.to_csv(os.path.join(save_dir, filename), index=False)


def plot_correlation_matrix(df, traits, save_dir, title="Trait Correlations"):
    """Plot correlation matrix for personality traits."""
    # Extract trait columns
    trait_cols = [f'target_{trait}' for trait in traits]
    trait_data = df[trait_cols]
    
    # Rename columns for readability
    trait_names = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
    trait_data.columns = trait_names
    
    # Calculate correlation
    corr = trait_data.corr()
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, 
                square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                vmin=-1, vmax=1, fmt='.3f')
    plt.title(title)
    plt.tight_layout()
    
    os.makedirs(save_dir, exist_ok=True)
    filename = f'correlation_{title.replace(" ", "_").lower()}.png'
    plt.savefig(os.path.join(save_dir, filename))
    plt.close()


