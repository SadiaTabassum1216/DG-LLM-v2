import torch
import torch.nn as nn
import torch.nn.functional as F

class NeuralDecompositionLayer(nn.Module):
    """
    A learnable module that decomposes a raw traffic signal into K frequency modes.
    Uses multi-scale 1D convolutions across the time dimension to extract patterns.
    """
    def __init__(self, input_dim, K, num_nodes, time_steps):
        super().__init__()
        self.K = K
        self.input_dim = input_dim
        self.num_nodes = num_nodes
        self.time_steps = time_steps
        
        # We use a set of 1D convolutions with different kernel sizes to act as
        # band-pass filters for different frequency components.
        self.mode_extractors = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels=input_dim, out_channels=16, kernel_size=(2 * i + 3), padding=(2 * i + 3) // 2),
                nn.GELU(),
                nn.Conv1d(in_channels=16, out_channels=1, kernel_size=1)
            ) for i in range(K)
        ])
        
    def forward(self, x):
        """
        Args:
            x: Raw input data of shape [Batch, Time, Nodes, Features]
        Returns:
            decomposed_modes: Shape [Batch, K, Time, Nodes, 1]
        """
        B, T, N, F_dim = x.shape
        
        # Reshape to [Batch * Nodes, Features, Time] for Conv1d over time
        x_reshaped = x.permute(0, 2, 3, 1).reshape(B * N, F_dim, T)
        
        modes = []
        for i in range(self.K):
            # Extract mode: [Batch * Nodes, 1, Time]
            mode_i = self.mode_extractors[i](x_reshaped)
            
            # Reshape back to [Batch, Time, Nodes, 1]
            mode_i = mode_i.reshape(B, N, 1, T).permute(0, 3, 1, 2)
            modes.append(mode_i)
            
        # Stack all modes to get [Batch, K, Time, Nodes, 1]
        out = torch.stack(modes, dim=1)
        return out
