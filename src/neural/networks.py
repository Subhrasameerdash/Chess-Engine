"""
Neural Network Architectures for Chess Position Evaluation

This module implements various neural network architectures including:
- Simple feedforward networks for position evaluation
- Convolutional networks for spatial pattern recognition
- ResNet-style architectures for deep learning
- Dual-head networks for policy and value prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import chess
import numpy as np
from typing import Tuple, List, Optional
from ..config import BOARD_SIZE, INPUT_PLANES, HIDDEN_SIZE, POLICY_OUTPUT


class BoardEncoder:
    """
    Encode chess positions into neural network input format.
    
    Uses multiple 8x8 binary planes to represent piece positions,
    castling rights, en passant, and other game state information.
    """
    
    def __init__(self):
        """Initialize board encoder."""
        # Piece type mapping
        self.piece_to_plane = {
            chess.PAWN: 0,
            chess.KNIGHT: 1, 
            chess.BISHOP: 2,
            chess.ROOK: 3,
            chess.QUEEN: 4,
            chess.KING: 5
        }
    
    def encode_board(self, board: chess.Board) -> torch.Tensor:
        """
        Encode board position into neural network input.
        
        Args:
            board: Chess board to encode
            
        Returns:
            Tensor of shape (12, 8, 8) representing the position
        """
        # 12 planes: 6 piece types × 2 colors
        planes = torch.zeros(12, 8, 8)
        
        # Encode pieces
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is not None:
                # Get plane index: piece_type + (6 if black)
                plane_idx = self.piece_to_plane[piece.piece_type]
                if piece.color == chess.BLACK:
                    plane_idx += 6
                
                # Convert square to row, col
                row = 7 - chess.square_rank(square)  # Flip for white's perspective
                col = chess.square_file(square)
                
                planes[plane_idx, row, col] = 1.0
        
        return planes
    
    def encode_board_with_history(self, board: chess.Board, 
                                history_length: int = 8) -> torch.Tensor:
        """
        Encode board with move history for temporal awareness.
        
        Args:
            board: Current board position
            history_length: Number of previous positions to include
            
        Returns:
            Tensor of shape (12 * (history_length + 1), 8, 8)
        """
        total_planes = 12 * (history_length + 1)
        encoded = torch.zeros(total_planes, 8, 8)
        
        # Store current position
        board_copy = board.copy()
        positions = [board_copy.copy()]
        
        # Get previous positions by undoing moves
        for _ in range(min(history_length, len(board.move_stack))):
            if board_copy.move_stack:
                board_copy.pop()
                positions.append(board_copy.copy())
        
        # Encode each position
        for i, pos in enumerate(positions):
            start_plane = i * 12
            encoded[start_plane:start_plane + 12] = self.encode_board(pos)
        
        return encoded
    
    def encode_board_full(self, board: chess.Board) -> torch.Tensor:
        """
        Full board encoding with additional game state information.
        
        Args:
            board: Chess board to encode
            
        Returns:
            Tensor with board state, castling rights, en passant, etc.
        """
        # Base 12 planes for pieces
        planes = self.encode_board(board)
        
        # Add additional planes for game state
        additional_planes = torch.zeros(8, 8, 8)  # 8 extra planes
        
        # Castling rights (4 planes)
        if board.has_kingside_castling_rights(chess.WHITE):
            additional_planes[0].fill_(1.0)
        if board.has_queenside_castling_rights(chess.WHITE):
            additional_planes[1].fill_(1.0)
        if board.has_kingside_castling_rights(chess.BLACK):
            additional_planes[2].fill_(1.0)
        if board.has_queenside_castling_rights(chess.BLACK):
            additional_planes[3].fill_(1.0)
        
        # En passant target square (1 plane)
        if board.ep_square is not None:
            row = 7 - chess.square_rank(board.ep_square)
            col = chess.square_file(board.ep_square)
            additional_planes[4, row, col] = 1.0
        
        # Side to move (1 plane)
        if board.turn == chess.WHITE:
            additional_planes[5].fill_(1.0)
        
        # Halfmove clock normalized (1 plane)
        normalized_halfmove = min(board.halfmove_clock / 50.0, 1.0)
        additional_planes[6].fill_(normalized_halfmove)
        
        # Fullmove number normalized (1 plane)
        normalized_fullmove = min(board.fullmove_number / 100.0, 1.0)
        additional_planes[7].fill_(normalized_fullmove)
        
        # Concatenate all planes
        full_encoding = torch.cat([planes, additional_planes], dim=0)
        
        return full_encoding


class SimpleChessNet(nn.Module):
    """
    Simple feedforward neural network for chess position evaluation.
    
    Takes flattened board representation and outputs position value.
    """
    
    def __init__(self, input_size: int = 768, hidden_size: int = 512, 
                 dropout: float = 0.3):
        """
        Initialize simple chess network.
        
        Args:
            input_size: Size of input (12 * 8 * 8 = 768 for basic encoding)
            hidden_size: Size of hidden layers
            dropout: Dropout probability
        """
        super().__init__()
        
        self.encoder = BoardEncoder()
        
        # Feedforward layers
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_size // 2, 1),
            nn.Tanh()  # Output between -1 and 1
        )
    
    def forward(self, board_tensor: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            board_tensor: Board encoding of shape (batch, 12, 8, 8)
            
        Returns:
            Value predictions of shape (batch, 1)
        """
        batch_size = board_tensor.shape[0]
        
        # Flatten board representation
        x = board_tensor.view(batch_size, -1)
        
        # Apply feedforward layers
        value = self.layers(x)
        
        return value
    
    def predict_position(self, board: chess.Board) -> float:
        """
        Predict value of a single position.
        
        Args:
            board: Chess board to evaluate
            
        Returns:
            Position value between -1 and 1
        """
        self.eval()
        with torch.no_grad():
            encoded = self.encoder.encode_board(board).unsqueeze(0)
            value = self.forward(encoded)
            return value.item()


class ConvChessNet(nn.Module):
    """
    Convolutional neural network for chess position evaluation.
    
    Uses convolutional layers to capture spatial patterns on the board.
    """
    
    def __init__(self, input_planes: int = 12, filters: int = 256, 
                 num_blocks: int = 6):
        """
        Initialize convolutional chess network.
        
        Args:
            input_planes: Number of input planes (12 for basic encoding)
            filters: Number of convolutional filters
            num_blocks: Number of residual blocks
        """
        super().__init__()
        
        self.encoder = BoardEncoder()
        
        # Initial convolutional layer
        self.input_conv = nn.Conv2d(input_planes, filters, 
                                  kernel_size=3, padding=1)
        self.input_bn = nn.BatchNorm2d(filters)
        
        # Residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(filters) for _ in range(num_blocks)
        ])
        
        # Value head
        self.value_conv = nn.Conv2d(filters, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc = nn.Linear(64, 1)  # 8*8 = 64
        
        # Policy head (for future use)
        self.policy_conv = nn.Conv2d(filters, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(128, POLICY_OUTPUT)  # 2*8*8 = 128
    
    def forward(self, board_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            board_tensor: Board encoding of shape (batch, planes, 8, 8)
            
        Returns:
            Tuple of (value, policy) predictions
        """
        # Initial convolution
        x = F.relu(self.input_bn(self.input_conv(board_tensor)))
        
        # Residual blocks
        for block in self.blocks:
            x = block(x)
        
        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)  # Flatten
        value = torch.tanh(self.value_fc(value))
        
        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)  # Flatten
        policy = F.log_softmax(self.policy_fc(policy), dim=1)
        
        return value, policy
    
    def predict_position(self, board: chess.Board) -> Tuple[float, torch.Tensor]:
        """
        Predict value and policy for a single position.
        
        Args:
            board: Chess board to evaluate
            
        Returns:
            Tuple of (value, policy_logits)
        """
        self.eval()
        with torch.no_grad():
            encoded = self.encoder.encode_board(board).unsqueeze(0)
            value, policy = self.forward(encoded)
            return value.item(), policy.squeeze(0)


class ResidualBlock(nn.Module):
    """Residual block for deep convolutional networks."""
    
    def __init__(self, filters: int):
        """
        Initialize residual block.
        
        Args:
            filters: Number of filters
        """
        super().__init__()
        
        self.conv1 = nn.Conv2d(filters, filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(filters)
        
        self.conv2 = nn.Conv2d(filters, filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(filters)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        residual = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += residual  # Residual connection
        out = F.relu(out)
        
        return out


class AlphaZeroNet(nn.Module):
    """
    AlphaZero-style neural network architecture.
    
    Combines convolutional feature extraction with dual heads
    for value and policy prediction.
    """
    
    def __init__(self, input_planes: int = 20, filters: int = 256, 
                 num_blocks: int = 10):
        """
        Initialize AlphaZero-style network.
        
        Args:
            input_planes: Number of input planes (20 for full encoding)
            filters: Number of convolutional filters
            num_blocks: Number of residual blocks
        """
        super().__init__()
        
        self.encoder = BoardEncoder()
        
        # Convolutional tower
        self.input_conv = nn.Conv2d(input_planes, filters, 
                                  kernel_size=3, padding=1, bias=False)
        self.input_bn = nn.BatchNorm2d(filters)
        
        # Residual tower
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(filters) for _ in range(num_blocks)
        ])
        
        # Value head
        self.value_conv = nn.Conv2d(filters, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(64, 256)
        self.value_fc2 = nn.Linear(256, 1)
        
        # Policy head
        self.policy_conv = nn.Conv2d(filters, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(128, POLICY_OUTPUT)
    
    def forward(self, board_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the network.
        
        Args:
            board_tensor: Board encoding of shape (batch, planes, 8, 8)
            
        Returns:
            Tuple of (value, policy) predictions
        """
        # Convolutional tower
        x = F.relu(self.input_bn(self.input_conv(board_tensor)))
        
        # Residual blocks
        for block in self.residual_blocks:
            x = block(x)
        
        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        
        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy = F.log_softmax(self.policy_fc(policy), dim=1)
        
        return value, policy
    
    def predict(self, board: chess.Board) -> Tuple[float, np.ndarray]:
        """
        Predict value and policy for a position.
        
        Args:
            board: Chess board to evaluate
            
        Returns:
            Tuple of (value, policy_probabilities)
        """
        self.eval()
        with torch.no_grad():
            encoded = self.encoder.encode_board_full(board).unsqueeze(0)
            value, log_policy = self.forward(encoded)
            
            value_scalar = value.item()
            policy_probs = torch.exp(log_policy).squeeze(0).numpy()
            
            return value_scalar, policy_probs


def create_model(model_type: str = "simple", **kwargs) -> nn.Module:
    """
    Factory function to create neural network models.
    
    Args:
        model_type: Type of model ("simple", "conv", "alphazero")
        **kwargs: Additional arguments for model creation
        
    Returns:
        Neural network model
    """
    if model_type == "simple":
        return SimpleChessNet(**kwargs)
    elif model_type == "conv":
        return ConvChessNet(**kwargs)
    elif model_type == "alphazero":
        return AlphaZeroNet(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def test_networks():
    """Test neural network architectures."""
    print("Testing neural network architectures...")
    
    # Create test board
    board = chess.Board()
    
    # Test simple network
    print("\n1. Testing SimpleChessNet:")
    simple_net = SimpleChessNet()
    value = simple_net.predict_position(board)
    print(f"   Starting position value: {value:.4f}")
    
    # Test convolutional network
    print("\n2. Testing ConvChessNet:")
    conv_net = ConvChessNet()
    value, policy = conv_net.predict_position(board)
    print(f"   Starting position value: {value:.4f}")
    print(f"   Policy tensor shape: {policy.shape}")
    
    # Test AlphaZero network
    print("\n3. Testing AlphaZeroNet:")
    az_net = AlphaZeroNet()
    value, policy = az_net.predict(board)
    print(f"   Starting position value: {value:.4f}")
    print(f"   Policy shape: {policy.shape}")
    
    print("\nNeural network tests completed!")


if __name__ == "__main__":
    test_networks()