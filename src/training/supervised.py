"""
Training Infrastructure for Chess Neural Networks

This module provides training pipelines for supervised learning from chess games
and reinforcement learning through self-play.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import chess
import chess.pgn
import io
import os
import time
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from ..neural.networks import BoardEncoder, create_model
from ..engine.board import ChessBoard
from ..engine.evaluation import Evaluator
from ..config import BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY


@dataclass
class TrainingConfig:
    """Configuration for training process."""
    model_type: str = "simple"
    batch_size: int = BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    num_epochs: int = 10
    save_interval: int = 1000
    validation_split: float = 0.1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class ChessDataset(Dataset):
    """
    Dataset for chess positions and evaluations.
    
    Can be used for supervised learning from game databases or
    self-play training data.
    """
    
    def __init__(self, positions: List[str], values: List[float], 
                 moves: Optional[List[str]] = None):
        """
        Initialize chess dataset.
        
        Args:
            positions: List of FEN strings
            values: List of position evaluations (-1 to 1)
            moves: Optional list of best moves (UCI format)
        """
        self.positions = positions
        self.values = values
        self.moves = moves if moves else [None] * len(positions)
        self.encoder = BoardEncoder()
        
        assert len(positions) == len(values), "Positions and values must have same length"
        assert len(positions) == len(self.moves), "Positions and moves must have same length"
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.positions)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get dataset item.
        
        Args:
            idx: Index of item to retrieve
            
        Returns:
            Dictionary with 'position', 'value', and optionally 'move'
        """
        # Parse FEN and encode position
        try:
            board = chess.Board(self.positions[idx])
            position_tensor = self.encoder.encode_board(board)
        except ValueError:
            # If FEN is invalid, use starting position
            board = chess.Board()
            position_tensor = self.encoder.encode_board(board)
        
        # Prepare return data
        data = {
            'position': position_tensor,
            'value': torch.tensor(self.values[idx], dtype=torch.float32)
        }
        
        # Add move if available
        if self.moves[idx] is not None:
            # For now, we'll just store the move string
            # In a full implementation, this would be converted to policy target
            data['move'] = self.moves[idx]
        
        return data


class GameDataProcessor:
    """
    Process chess games to extract training data.
    
    Supports PGN files and can evaluate positions using engine or external evaluator.
    """
    
    def __init__(self, evaluator: Optional[Evaluator] = None):
        """
        Initialize game processor.
        
        Args:
            evaluator: Chess position evaluator (creates default if None)
        """
        self.evaluator = evaluator if evaluator else Evaluator()
    
    def process_pgn_file(self, pgn_file: str, max_games: int = 1000,
                        min_rating: int = 1800) -> Tuple[List[str], List[float], List[str]]:
        """
        Process PGN file to extract training positions.
        
        Args:
            pgn_file: Path to PGN file
            max_games: Maximum number of games to process
            min_rating: Minimum player rating to include
            
        Returns:
            Tuple of (positions, values, moves)
        """
        positions = []
        values = []
        moves = []
        
        try:
            with open(pgn_file, 'r') as f:
                games_processed = 0
                
                while games_processed < max_games:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    
                    # Check player ratings
                    white_rating = self._get_rating(game.headers.get('WhiteElo', '0'))
                    black_rating = self._get_rating(game.headers.get('BlackElo', '0'))
                    
                    if white_rating >= min_rating and black_rating >= min_rating:
                        game_positions, game_values, game_moves = self._process_game(game)
                        positions.extend(game_positions)
                        values.extend(game_values)
                        moves.extend(game_moves)
                        
                        games_processed += 1
                        
                        if games_processed % 100 == 0:
                            print(f"Processed {games_processed} games, {len(positions)} positions")
        
        except FileNotFoundError:
            print(f"PGN file not found: {pgn_file}")
        
        return positions, values, moves
    
    def _get_rating(self, rating_str: str) -> int:
        """Extract numeric rating from rating string."""
        try:
            return int(rating_str)
        except (ValueError, TypeError):
            return 0
    
    def _process_game(self, game) -> Tuple[List[str], List[float], List[str]]:
        """
        Process a single game to extract positions and evaluations.
        
        Args:
            game: Chess game from PGN
            
        Returns:
            Tuple of (positions, values, moves) from this game
        """
        positions = []
        values = []
        moves = []
        
        board = game.board()
        result = game.headers.get('Result', '*')
        
        # Convert result to numerical outcome
        if result == '1-0':
            final_value = 1.0  # White wins
        elif result == '0-1':
            final_value = -1.0  # Black wins
        else:
            final_value = 0.0  # Draw
        
        move_number = 0
        for move in game.mainline_moves():
            # Evaluate position before move
            if move_number >= 10:  # Skip opening moves
                position_fen = board.fen()
                
                # Use mix of game outcome and position evaluation
                pos_eval = self.evaluator.evaluate(ChessBoard(position_fen))
                # Normalize evaluation (-1 to 1)
                normalized_eval = np.tanh(pos_eval / 100.0)
                
                # Blend with game outcome (favor outcome more in endgame)
                game_progress = min(move_number / 40.0, 1.0)
                blended_value = (normalized_eval * (1 - game_progress) + 
                               final_value * game_progress)
                
                # Flip value for black's perspective
                if not board.turn:
                    blended_value = -blended_value
                
                positions.append(position_fen)
                values.append(blended_value)
                moves.append(move.uci())
            
            board.push(move)
            move_number += 1
        
        return positions, values, moves
    
    def create_synthetic_dataset(self, num_positions: int = 1000) -> ChessDataset:
        """
        Create synthetic training dataset using random positions.
        
        Args:
            num_positions: Number of positions to generate
            
        Returns:
            Chess dataset with synthetic positions
        """
        positions = []
        values = []
        
        print(f"Generating {num_positions} synthetic positions...")
        
        for i in range(num_positions):
            # Start with standard position and make random moves
            board = ChessBoard()
            
            # Make 10-40 random moves to get diverse positions
            num_moves = np.random.randint(10, 40)
            
            for _ in range(num_moves):
                legal_moves = board.get_legal_moves()
                if not legal_moves or board.is_game_over():
                    break
                
                # Choose random move
                move = np.random.choice(legal_moves)
                board.make_move(move)
            
            # Evaluate final position
            if not board.is_game_over():
                evaluation = self.evaluator.evaluate(board)
                normalized_eval = np.tanh(evaluation / 100.0)
                
                positions.append(board.get_fen())
                values.append(normalized_eval)
            
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1} positions")
        
        return ChessDataset(positions, values)


class Trainer:
    """
    Neural network trainer for chess models.
    
    Supports supervised learning and provides utilities for model management.
    """
    
    def __init__(self, config: TrainingConfig):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        self.device = torch.device(config.device)
        
        # Create model
        self.model = create_model(config.model_type).to(self.device)
        
        # Optimizer and loss
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        self.criterion = nn.MSELoss()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
    
    def train_supervised(self, dataset: ChessDataset) -> Dict[str, List[float]]:
        """
        Train model using supervised learning.
        
        Args:
            dataset: Training dataset
            
        Returns:
            Training history dictionary
        """
        # Split dataset
        val_size = int(len(dataset) * self.config.validation_split)
        train_size = len(dataset) - val_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        print(f"Training on {train_size} positions, validating on {val_size}")
        print(f"Using device: {self.device}")
        
        # Training loop
        for epoch in range(self.config.num_epochs):
            # Training phase
            train_loss = self._train_epoch(train_loader)
            
            # Validation phase
            val_loss = self._validate_epoch(val_loader)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            print(f"Epoch {epoch + 1}/{self.config.num_epochs}: "
                  f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save model periodically
            if (epoch + 1) % self.config.save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}.pt")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def _train_epoch(self, data_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in data_loader:
            positions = batch['position'].to(self.device)
            targets = batch['value'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if hasattr(self.model, 'forward') and 'AlphaZero' in str(type(self.model)):
                # Handle dual-head networks
                values, _ = self.model(positions)
                values = values.squeeze()
            else:
                # Single-head value network
                values = self.model(positions).squeeze()
            
            # Compute loss
            loss = self.criterion(values, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def _validate_epoch(self, data_loader: DataLoader) -> float:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in data_loader:
                positions = batch['position'].to(self.device)
                targets = batch['value'].to(self.device)
                
                # Forward pass
                if hasattr(self.model, 'forward') and 'AlphaZero' in str(type(self.model)):
                    values, _ = self.model(positions)
                    values = values.squeeze()
                else:
                    values = self.model(positions).squeeze()
                
                # Compute loss
                loss = self.criterion(values, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def save_model(self, filename: str):
        """Save model to file."""
        os.makedirs("models", exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, os.path.join("models", filename))
        print(f"Model saved to models/{filename}")
    
    def load_model(self, filename: str):
        """Load model from file."""
        checkpoint = torch.load(os.path.join("models", filename), 
                              map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'train_losses' in checkpoint:
            self.train_losses = checkpoint['train_losses']
        if 'val_losses' in checkpoint:
            self.val_losses = checkpoint['val_losses']
        
        print(f"Model loaded from models/{filename}")
    
    def train_from_selfplay_data(self, positions: List[str], policies: List[Dict], 
                                values: List[float], num_epochs: int = 5):
        """
        Train model on self-play data.
        
        Args:
            positions: List of FEN positions
            policies: List of move probability dictionaries
            values: List of game outcomes
            num_epochs: Number of training epochs
        """
        print(f"Training on {len(positions)} self-play positions...")
        
        # Create dataset from self-play data
        dataset = ChessDataset(positions, values)
        
        # Create data loader
        data_loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        # Training loop
        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0
            
            self.model.train()
            for batch in data_loader:
                positions_tensor = batch['position'].to(self.device)
                values_tensor = batch['value'].to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                
                if hasattr(self.model, 'forward') and 'AlphaZero' in str(type(self.model)):
                    # Dual-head network (value + policy)
                    predicted_values, predicted_policies = self.model(positions_tensor)
                    predicted_values = predicted_values.squeeze()
                    
                    # For now, just train on values (policy training would require 
                    # converting move dictionaries to tensor format)
                    loss = self.criterion(predicted_values, values_tensor)
                else:
                    # Single-head value network
                    predicted_values = self.model(positions_tensor).squeeze()
                    loss = self.criterion(predicted_values, values_tensor)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
            print(f"Self-play epoch {epoch + 1}/{num_epochs}: Loss = {avg_loss:.4f}")
        
        print("Self-play training completed!")


def test_training():
    """Test training infrastructure."""
    print("Testing training infrastructure...")
    
    # Create synthetic dataset
    processor = GameDataProcessor()
    dataset = processor.create_synthetic_dataset(100)
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test data loading
    sample = dataset[0]
    print(f"Sample position shape: {sample['position'].shape}")
    print(f"Sample value: {sample['value'].item():.4f}")
    
    # Create trainer
    config = TrainingConfig(
        model_type="simple",
        num_epochs=2,
        batch_size=16
    )
    
    trainer = Trainer(config)
    print(f"Model parameters: {sum(p.numel() for p in trainer.model.parameters()):,}")
    
    # Train for a few epochs
    print("\nStarting training...")
    history = trainer.train_supervised(dataset)
    
    print(f"Final train loss: {history['train_losses'][-1]:.4f}")
    print(f"Final val loss: {history['val_losses'][-1]:.4f}")
    
    print("Training test completed!")


if __name__ == "__main__":
    test_training()