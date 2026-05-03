"""
GRU-based decoder for brain-to-text neural decoding.
Combines day-specific input layers, multi-layer GRU, and phoneme classification head.
"""

import torch
import torch.nn as nn


class GRUDecoder(nn.Module):
    """
    GRU-based neural decoder for converting neural activity to phoneme predictions.
    
    Architecture:
    1. Day-specific input layers: Projects neural data to shared latent space per session
    2. Optional strided input patching: Concatenates temporal patches for additional context
    3. Multi-layer GRU: Recurrent processing across time
    4. Output classification layer: Maps hidden states to phoneme logits
    
    Attributes:
        day_weights (nn.ParameterList): Day-specific transformation matrices [n_days, neural_dim, neural_dim]
        day_biases (nn.ParameterList): Day-specific bias vectors [n_days, 1, neural_dim]
        gru (nn.GRU): Multi-layer GRU core
        out (nn.Linear): Output projection to phoneme class logits
        h0 (nn.Parameter): Learnable initial hidden state
    """
    
    def __init__(
        self,
        neural_dim,
        n_units,
        n_days,
        n_classes,
        rnn_dropout=0.0,
        input_dropout=0.0,
        n_layers=5,
        patch_size=0,
        patch_stride=0,
    ):
        """
        Args:
            neural_dim (int): Number of neural input features (e.g., 512)
            n_units (int): Number of hidden units per GRU layer
            n_days (int): Number of unique recording sessions/days
            n_classes (int): Number of output classes (phonemes, e.g., 41)
            rnn_dropout (float): Dropout rate within GRU layers. Default: 0.0
            input_dropout (float): Dropout rate for day-specific input layer output. Default: 0.0
            n_layers (int): Number of stacked GRU layers. Default: 5
            patch_size (int): Temporal patch size for strided input processing. 0 = disabled. Default: 0
            patch_stride (int): Stride for temporal patch extraction. Default: 0
        """
        super().__init__()
        
        self.neural_dim = neural_dim
        self.n_units = n_units
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.n_days = n_days
        self.rnn_dropout = rnn_dropout
        self.input_dropout = input_dropout
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        
        # Day-specific input layer (identity-initialized for stable learning)
        # Each day gets its own linear transformation to project to shared latent space
        self.day_weights = nn.ParameterList([
            nn.Parameter(torch.eye(neural_dim, dtype=torch.float32))
            for _ in range(n_days)
        ])
        self.day_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(1, neural_dim, dtype=torch.float32))
            for _ in range(n_days)
        ])
        
        # Activation and dropout for day layer
        self.day_layer_activation = nn.Softsign()  # Softsign is a smoother alternative to tanh
        self.day_layer_dropout = nn.Dropout(input_dropout)
        
        # Determine GRU input size (may be expanded if using patches)
        self.input_size = neural_dim
        if patch_size > 0:
            # If patching, flattened patch becomes the input
            self.input_size = neural_dim * patch_size
        
        # Multi-layer GRU core
        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=n_units,
            num_layers=n_layers,
            dropout=rnn_dropout,
            batch_first=True,  # Input/output format: [batch, time, features]
            bidirectional=False,
        )
        
        # Initialize GRU weights: orthogonal for recurrent, Xavier for input
        for name, param in self.gru.named_parameters():
            if 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
        
        # Output classification layer (phoneme logits)
        self.out = nn.Linear(n_units, n_classes)
        nn.init.xavier_uniform_(self.out.weight)
        
        # Learnable initial hidden state (shared across batch)
        self.h0 = nn.Parameter(torch.zeros(1, 1, n_units, dtype=torch.float32))
        nn.init.xavier_uniform_(self.h0)
    
    def forward(self, x, day_idx, states=None, return_state=False):
        """
        Forward pass through the decoder.
        
        Args:
            x (torch.Tensor): Neural features. Shape: [batch, time, neural_dim]
            day_idx (torch.Tensor): Day index for each batch item. Shape: [batch]
            states (torch.Tensor, optional): Initial hidden state. Shape: [n_layers, batch, n_units]
                If None, uses learnable h0.
            return_state (bool): If True, return final hidden states. Default: False
            
        Returns:
            torch.Tensor: Phoneme logits. Shape: [batch, time, n_classes]
            OR
            tuple: (logits, hidden_states) if return_state=True
        """
        batch_size, time_steps, _ = x.shape
        
        # ============ Day-specific input layer ============
        # Project each trial's neural data using its day-specific transformation
        day_weights_batch = torch.stack([self.day_weights[int(d)] for d in day_idx], dim=0)  # [batch, neural_dim, neural_dim]
        day_biases_batch = torch.cat([self.day_biases[int(d)] for d in day_idx], dim=0).unsqueeze(1)  # [batch, 1, neural_dim]
        
        # x: [batch, time, neural_dim]
        # Apply day_weights: [batch, time, neural_dim] @ [batch, neural_dim, neural_dim] -> [batch, time, neural_dim]
        x = torch.einsum('btd,bdk->btk', x, day_weights_batch) + day_biases_batch
        x = self.day_layer_activation(x)
        
        if self.input_dropout > 0:
            x = self.day_layer_dropout(x)
        
        # ============ Optional strided input patching ============
        if self.patch_size > 0:
            # Extract sliding window patches along time axis
            # Original: [batch, time, neural_dim]
            # Goal: [batch, num_patches, patch_size * neural_dim]
            
            x = x.unsqueeze(1)  # [batch, 1, time, neural_dim]
            x = x.permute(0, 3, 1, 2)  # [batch, neural_dim, 1, time]
            
            # Unfold along time dimension (last dim) with patch_size and patch_stride
            x = x.unfold(3, self.patch_size, self.patch_stride)  # [batch, neural_dim, 1, num_patches, patch_size]
            
            # Remove singleton height dimension
            x = x.squeeze(2)  # [batch, neural_dim, num_patches, patch_size]
            x = x.permute(0, 2, 3, 1)  # [batch, num_patches, patch_size, neural_dim]
            
            # Flatten patch and features together
            x = x.reshape(batch_size, x.size(1), -1)  # [batch, num_patches, patch_size * neural_dim]
        
        # ============ GRU core ============
        if states is None:
            # Initialize hidden states: [n_layers, batch, n_units]
            states = self.h0.expand(self.n_layers, batch_size, self.n_units).contiguous()
        
        output, hidden_states = self.gru(x, states)  # output: [batch, time/num_patches, n_units]
        
        # ============ Output projection ============
        logits = self.out(output)  # [batch, time/num_patches, n_classes]
        
        if return_state:
            return logits, hidden_states
        
        return logits
