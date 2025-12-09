"""
Neural Network Model Definitions
Modularized from train_model_pytorch_optimized.py
"""
import torch
import torch.nn as nn
import torchvision.models as models

class OptimizedPersonalityNet(nn.Module):
    """Optimized neural network for personality prediction (MLP only)."""
    def __init__(self, input_size=53, hidden_sizes=[128, 64, 32], dropout=0.3):
        super(OptimizedPersonalityNet, self).__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.dropout_rate = dropout
        layers = []
        prev_size = input_size
        layers.append(nn.BatchNorm1d(input_size))
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)
        self._initialize_weights()
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    def forward(self, x):
        return self.network(x).squeeze()

class HybridPersonalityNet(nn.Module):
    """
    Hybrid Model: ResNet-18 (Spectrogram) + MLP (Statistical Features).
    """
    def __init__(self, input_feature_size=1359, hidden_sizes=[512, 128], dropout=0.3):
        super(HybridPersonalityNet, self).__init__()
        
        # --- Branch A: CNN (ResNet-18) for Spectrograms ---
        # Load pre-trained ResNet-18
        # Note: 'pretrained=True' is deprecated in newer versions for 'weights', 
        # but for compatibility we check or use standard. 
        # We'll use the standard constructor and modify conv1.
        self.resnet = models.resnet18(pretrained=True)
        
        # Modify first layer to accept 1 channel (Grayscale Spectrogram) instead of 3 (RGB)
        # We sum the weights of the original 3 channels to initialize the single channel
        original_weights = self.resnet.conv1.weight.data.clone()
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.resnet.conv1.weight.data = torch.sum(original_weights, dim=1, keepdim=True)
        
        # Remove the final fully connected layer (fc)
        # ResNet-18 output before fc is 512
        self.resnet_out_size = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity() # Pass through
        
        # --- Branch B: MLP for Statistical Features ---
        self.mlp = nn.Sequential(
            nn.BatchNorm1d(input_feature_size),
            nn.Linear(input_feature_size, hidden_sizes[0]),
            nn.BatchNorm1d(hidden_sizes[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.BatchNorm1d(hidden_sizes[1]),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.mlp_out_size = hidden_sizes[1]
        
        # --- Fusion Layer ---
        fusion_input_size = self.resnet_out_size + self.mlp_out_size
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 5), # Output: 5 Personality Traits
            nn.Sigmoid()      # Scale to 0-1
        )
        
    def forward(self, x_spec, x_feat):
        """
        Args:
            x_spec: Spectrogram tensor [Batch, 1, Freq, Time]
            x_feat: Feature vector [Batch, Input_Size]
        """
        # Branch A
        # ResNet expects [B, 3, H, W] usually, but we modded conv1 for [B, 1, H, W]
        resnet_out = self.resnet(x_spec) # [B, 512]
        
        # Branch B
        mlp_out = self.mlp(x_feat)       # [B, 128]
        
        # Fusion
        combined = torch.cat((resnet_out, mlp_out), dim=1)
        output = self.fusion(combined)
        
        return output

class CRNNPersonalityNet(nn.Module):
    """
    CRNN Model: ResNet-34 (Spectrogram) + LSTM + MLP (Statistical Features).
    """
    def __init__(self, input_feature_size=1359, hidden_sizes=[512, 128], dropout=0.3):
        super(CRNNPersonalityNet, self).__init__()
        
        # --- Branch A: CNN (ResNet-34) for Spectrograms ---
        # Load pre-trained ResNet-34
        self.resnet = models.resnet34(pretrained=True)
        
        # Modify first layer to accept 1 channel (Grayscale Spectrogram)
        original_weights = self.resnet.conv1.weight.data.clone()
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.resnet.conv1.weight.data = torch.sum(original_weights, dim=1, keepdim=True)
        
        # Remove the final fully connected layer and global pooling
        # We want to keep the spatial/temporal dimensions
        # ResNet-34 output before avgpool is [B, 512, H/32, W/32]
        # We will remove avgpool and fc
        modules = list(self.resnet.children())[:-2]
        self.resnet_features = nn.Sequential(*modules)
        
        # --- Temporal Layer (LSTM) ---
        # ResNet output shape: [B, 512, Freq_Dim, Time_Dim]
        # We need to pool over Freq_Dim and treat Time_Dim as sequence
        self.lstm_input_size = 512
        self.lstm_hidden_size = 256
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=self.lstm_hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        # Bidirectional output size = hidden_size * 2
        self.lstm_out_size = self.lstm_hidden_size * 2
        
        # --- Branch B: MLP for Statistical Features ---
        self.mlp = nn.Sequential(
            nn.BatchNorm1d(input_feature_size),
            nn.Linear(input_feature_size, hidden_sizes[0]),
            nn.BatchNorm1d(hidden_sizes[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.BatchNorm1d(hidden_sizes[1]),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.mlp_out_size = hidden_sizes[1]
        
        # --- Fusion Layer ---
        fusion_input_size = self.lstm_out_size + self.mlp_out_size
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 5), # Output: 5 Personality Traits
            nn.Sigmoid()      # Scale to 0-1
        )
        
    def forward(self, x_spec, x_feat):
        """
        Args:
            x_spec: Spectrogram tensor [Batch, 1, Freq, Time]
            x_feat: Feature vector [Batch, Input_Size]
        """
        # Branch A: ResNet Feature Extraction
        # x_spec: [B, 1, 128, T]
        features = self.resnet_features(x_spec) # [B, 512, F', T']
        
        # Prepare for LSTM
        # Pool over frequency dimension (F') to get [B, 512, 1, T'] -> [B, 512, T']
        # We use AdaptiveAvgPool to ensure fixed size if needed, or just mean
        features = torch.mean(features, dim=2) # [B, 512, T']
        
        # Permute for LSTM: [B, T', 512]
        features = features.permute(0, 2, 1)
        
        # LSTM
        lstm_out, _ = self.lstm(features) # [B, T', 512] (bidirectional)
        
        # Take the last time step output (or mean pooling over time)
        # Here we use the last time step for sequence classification
        # For bidirectional, we concat forward last and backward last
        # But lstm_out[:, -1, :] contains the last step of forward and first of backward?
        # Actually, standard practice for classification is often mean pooling or max pooling over time
        # Let's use Mean Pooling over time for robustness
        lstm_embedding = torch.mean(lstm_out, dim=1) # [B, 512]
        
        # Branch B: MLP
        mlp_out = self.mlp(x_feat)       # [B, 128]
        
        # Fusion
        combined = torch.cat((lstm_embedding, mlp_out), dim=1)
        output = self.fusion(combined)
        
        return output
