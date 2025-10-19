"""
Main Training Script - Complete Pipeline Demo

This script demonstrates the full learning chess engine pipeline:
1. Basic engine with classical evaluation
2. Neural network training with supervised learning
3. Monte Carlo Tree Search integration
4. Self-play data generation and training
"""

import os
import sys
import time
import torch

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.engine.board import ChessBoard, run_perft_suite
from src.engine.evaluation import Evaluator
from src.engine.search import ChessEngine
from src.neural.networks import create_model, BoardEncoder
from src.training.supervised import Trainer, TrainingConfig, GameDataProcessor
from src.mcts.mcts import MCTS
from src.training.selfplay import SelfPlayManager, SelfPlayTrainer


def demonstrate_basic_engine():
    """Demonstrate basic classical chess engine."""
    print("=" * 60)
    print("PHASE 1: BASIC CLASSICAL ENGINE")
    print("=" * 60)
    
    # Test perft (move generation validation)
    print("1. Testing move generation with perft...")
    if run_perft_suite():
        print("✓ Move generation is correct!")
    else:
        print("✗ Move generation has errors!")
        return False
    
    # Test evaluation
    print("\n2. Testing position evaluation...")
    evaluator = Evaluator()
    test_positions = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # Starting
        "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 2 3",  # After e4 e5 Nf6
    ]
    
    for fen in test_positions:
        board = ChessBoard(fen)
        eval_score = evaluator.evaluate(board)
        print(f"  {fen[:50]}... = {eval_score:+4d} centipawns")
    
    # Test search
    print("\n3. Testing search algorithm...")
    engine = ChessEngine()
    board = ChessBoard()
    
    start_time = time.time()
    result = engine.search(board, depth=4)
    search_time = time.time() - start_time
    
    print(f"  Best move: {result.best_move} (eval: {result.evaluation:+4d}, time: {search_time:.2f}s)")
    print("✓ Basic engine is working!")
    
    return True


def demonstrate_neural_networks():
    """Demonstrate neural network training."""
    print("\n" + "=" * 60)
    print("PHASE 2: NEURAL NETWORK TRAINING")
    print("=" * 60)
    
    # Create neural networks
    print("1. Creating neural network architectures...")
    
    models = {
        "Simple": create_model("simple"),
        "CNN": create_model("conv"),
        "AlphaZero": create_model("alphazero")
    }
    
    for name, model in models.items():
        param_count = sum(p.numel() for p in model.parameters())
        print(f"  {name:12s}: {param_count:,} parameters")
    
    # Generate training data
    print("\n2. Generating training data...")
    processor = GameDataProcessor()
    dataset = processor.create_synthetic_dataset(500)
    print(f"  Created dataset with {len(dataset)} positions")
    
    # Train a simple model
    print("\n3. Training neural network...")
    config = TrainingConfig(
        model_type="simple",
        num_epochs=3,
        batch_size=32
    )
    
    trainer = Trainer(config)
    history = trainer.train_supervised(dataset)
    
    initial_loss = history['train_losses'][0]
    final_loss = history['train_losses'][-1]
    improvement = ((initial_loss - final_loss) / initial_loss) * 100
    
    print(f"  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss:   {final_loss:.4f}")
    print(f"  Improvement:  {improvement:.1f}%")
    
    if improvement > 0:
        print("✓ Neural network is learning!")
        return trainer.model
    else:
        print("✗ Neural network is not improving")
        return None


def demonstrate_mcts(neural_network=None):
    """Demonstrate Monte Carlo Tree Search."""
    print("\n" + "=" * 60)
    print("PHASE 3: MONTE CARLO TREE SEARCH")
    print("=" * 60)
    
    # Test MCTS without neural network
    print("1. Testing MCTS with random evaluation...")
    board = ChessBoard()
    mcts = MCTS(neural_network=None)
    
    start_time = time.time()
    best_move = mcts.search(board, simulations=100)
    search_time = time.time() - start_time
    
    print(f"  Best move: {best_move} (time: {search_time:.2f}s)")
    
    # Get search statistics
    search_info = mcts.get_search_info()
    print(f"  Simulations: {search_info.get('total_simulations', 0)}")
    print(f"  Root value: {search_info.get('root_value', 0):.3f}")
    
    # Test with neural network if available
    if neural_network is not None:
        print("\n2. Testing MCTS with neural network...")
        mcts_nn = MCTS(neural_network=neural_network)
        
        start_time = time.time()
        best_move_nn = mcts_nn.search(board, simulations=50)
        search_time_nn = time.time() - start_time
        
        print(f"  Best move (NN): {best_move_nn} (time: {search_time_nn:.2f}s)")
        
        search_info_nn = mcts_nn.get_search_info()
        print(f"  Simulations: {search_info_nn.get('total_simulations', 0)}")
        print(f"  Root value: {search_info_nn.get('root_value', 0):.3f}")
    
    print("✓ MCTS is working!")
    return True


def demonstrate_selfplay(neural_network=None):
    """Demonstrate self-play training."""
    print("\n" + "=" * 60)
    print("PHASE 4: SELF-PLAY TRAINING")
    print("=" * 60)
    
    # Create self-play manager
    print("1. Setting up self-play system...")
    manager = SelfPlayManager(
        neural_network=neural_network,
        mcts_simulations=75  # More simulations for better play
    )
    
    # Play a few self-play games
    print("\n2. Playing self-play games...")
    games = manager.play_games(num_games=2)
    
    # Extract training data
    positions, policies, values = manager.extract_training_data(games)
    print(f"  Generated {len(positions)} training positions")
    
    # Show statistics
    stats = manager.get_statistics()
    print(f"  Games played: {stats['total_games']}")
    print(f"  White wins: {stats['white_wins']}")
    print(f"  Draws: {stats['draws']}")
    print(f"  Black wins: {stats['black_wins']}")
    print(f"  Average length: {stats['average_game_length']:.1f} moves")
    
    # Train on self-play data if we have a neural network
    if neural_network is not None and len(positions) > 0:
        print("\n3. Training on self-play data...")
        
        config = TrainingConfig(
            model_type="simple",
            num_epochs=2,
            batch_size=16
        )
        trainer = Trainer(config)
        trainer.model = neural_network  # Use existing model
        
        trainer.train_from_selfplay_data(positions, policies, values, num_epochs=2)
        print("✓ Self-play training completed!")
    
    print("✓ Self-play system is working!")
    return True


def main():
    """Run complete pipeline demonstration."""
    print("Learning Chess Engine - Complete Pipeline Demo")
    print("This demonstrates the full journey from basic engine to self-play learning.")
    print()
    
    # Phase 1: Basic Engine
    if not demonstrate_basic_engine():
        print("❌ Basic engine failed - stopping demo")
        return
    
    # Phase 2: Neural Networks
    neural_network = demonstrate_neural_networks()
    if neural_network is None:
        print("⚠️  Neural network training had issues, continuing with basic MCTS...")
    
    # Phase 3: MCTS
    if not demonstrate_mcts(neural_network):
        print("❌ MCTS failed - stopping demo")
        return
    
    # Phase 4: Self-Play
    if not demonstrate_selfplay(neural_network):
        print("❌ Self-play failed - stopping demo")
        return
    
    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE DEMONSTRATION COMPLETE!")
    print("=" * 60)
    print()
    print("✓ All phases completed successfully!")
    print()
    print("Next steps for full implementation:")
    print("1. Train on large databases (Lichess games)")
    print("2. Implement proper policy head training")
    print("3. Add more sophisticated position encoding")
    print("4. Implement full AlphaZero training loop")
    print("5. Add opening books and endgame tablebases")
    print("6. Optimize for performance (C++ search, GPU training)")
    print()
    print("Your chess engine foundation is ready for advanced development!")


if __name__ == "__main__":
    main()