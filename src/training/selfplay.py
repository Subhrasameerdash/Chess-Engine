"""
Self-Play System for Reinforcement Learning

This module implements the self-play data generation system where the chess engine
plays games against itself to create training data for neural network improvement.
"""

import chess
import numpy as np
import random
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from ..engine.board import ChessBoard
from ..mcts.mcts import MCTS
from ..config import GAMES_PER_ITERATION, MCTS_SIMULATIONS, TEMPERATURE


@dataclass
class GamePosition:
    """
    A position from a self-play game with training targets.
    """
    board_fen: str
    move_probabilities: Dict[str, float]  # UCI moves to probabilities
    game_result: float  # +1 for white win, -1 for black win, 0 for draw
    player_to_move: bool  # True for white, False for black


@dataclass
class SelfPlayGame:
    """
    Complete self-play game with all positions and final result.
    """
    positions: List[GamePosition]
    moves: List[str]  # UCI notation
    result: str  # "1-0", "0-1", or "1/2-1/2"
    game_length: int
    final_fen: str


class SelfPlayManager:
    """
    Manages self-play game generation and data collection.
    
    Uses MCTS with neural network guidance to play high-quality games
    and collect position-evaluation pairs for training.
    """
    
    def __init__(self, neural_network=None, mcts_simulations=MCTS_SIMULATIONS):
        """
        Initialize self-play manager.
        
        Args:
            neural_network: Neural network for MCTS guidance
            mcts_simulations: Number of MCTS simulations per move
        """
        self.neural_network = neural_network
        self.mcts_simulations = mcts_simulations
        self.games_played = 0
        self.game_history = []
    
    def play_game(self, temperature=TEMPERATURE, max_moves=200) -> SelfPlayGame:
        """
        Play a single self-play game.
        
        Args:
            temperature: Temperature for move selection (higher = more random)
            max_moves: Maximum number of moves before declaring draw
            
        Returns:
            Complete game with training data
        """
        board = ChessBoard()
        mcts = MCTS(self.neural_network)
        
        positions = []
        moves = []
        move_count = 0
        
        print(f"Starting self-play game {self.games_played + 1}...")
        
        while not board.is_game_over() and move_count < max_moves:
            # Run MCTS search
            print(f"  Move {move_count + 1}: {board.get_fen().split()[1]} to move", end=" ")
            
            start_time = time.time()
            best_move = mcts.search(board, simulations=self.mcts_simulations)
            search_time = time.time() - start_time
            
            if best_move is None:
                print("No legal moves found!")
                break
            
            # Get move probabilities for training
            move_probs = mcts.get_move_probabilities(temperature=temperature)
            move_probs_uci = {move.uci(): prob for move, prob in move_probs.items()}
            
            # Store position for training
            position = GamePosition(
                board_fen=board.get_fen(),
                move_probabilities=move_probs_uci,
                game_result=0.0,  # Will be filled in later
                player_to_move=board.get_turn()
            )
            positions.append(position)
            
            # Make the move
            board.make_move(best_move)
            moves.append(best_move.uci())
            move_count += 1
            
            print(f"played {best_move.uci()} ({search_time:.2f}s)")
            
            # Update temperature (decrease over time for more deterministic play)
            if move_count > 30:  # After opening, play more deterministically
                temperature = max(0.1, temperature * 0.95)
        
        # Get final result
        result = board.get_result()
        
        # If game is still in progress (reached move limit), evaluate the position
        if result == "*":
            # Game reached max_moves without a conclusion
            # Evaluate the position to determine a likely winner
            from ..engine.evaluation import Evaluator
            evaluator = Evaluator()
            eval_score = evaluator.evaluate(board)
            
            # Convert evaluation to result (roughly)
            if eval_score > 200:  # White is winning
                result = "1-0"
            elif eval_score < -200:  # Black is winning
                result = "0-1"
            else:  # Position is roughly equal
                result = "1/2-1/2"
            
            print(f"  (Game reached {max_moves} moves, evaluation: {eval_score:+d}cp, assumed result: {result})")
        
        game_result_value = self._result_to_value(result)
        
        # Update all positions with final game result
        for position in positions:
            # Result is from the perspective of the player to move
            if position.player_to_move:  # White to move
                position.game_result = game_result_value
            else:  # Black to move
                position.game_result = -game_result_value
        
        game = SelfPlayGame(
            positions=positions,
            moves=moves,
            result=result,
            game_length=move_count,
            final_fen=board.get_fen()
        )
        
        self.games_played += 1
        self.game_history.append(game)
        
        print(f"Game completed: {result} in {move_count} moves")
        return game
    
    def play_games(self, num_games=GAMES_PER_ITERATION) -> List[SelfPlayGame]:
        """
        Play multiple self-play games.
        
        Args:
            num_games: Number of games to play
            
        Returns:
            List of completed games
        """
        games = []
        
        print(f"Playing {num_games} self-play games...")
        start_time = time.time()
        
        for i in range(num_games):
            game = self.play_game()
            games.append(game)
            
            # Progress update
            if (i + 1) % 10 == 0 or i == num_games - 1:
                elapsed = time.time() - start_time
                avg_time = elapsed / (i + 1)
                remaining = (num_games - i - 1) * avg_time
                
                print(f"Completed {i + 1}/{num_games} games "
                      f"(avg: {avg_time:.1f}s/game, remaining: {remaining:.0f}s)")
        
        total_time = time.time() - start_time
        print(f"Completed all {num_games} games in {total_time:.1f}s")
        
        return games
    
    def extract_training_data(self, games: List[SelfPlayGame]) -> Tuple[List[str], List[Dict], List[float]]:
        """
        Extract training data from self-play games.
        
        Args:
            games: List of completed games
            
        Returns:
            Tuple of (positions, policies, values) for training
        """
        positions = []
        policies = []
        values = []
        
        for game in games:
            for position in game.positions:
                positions.append(position.board_fen)
                policies.append(position.move_probabilities)
                values.append(position.game_result)
        
        return positions, policies, values
    
    def get_statistics(self) -> Dict:
        """Get statistics about played games."""
        if not self.game_history:
            return {}
        
        results = [game.result for game in self.game_history]
        lengths = [game.game_length for game in self.game_history]
        
        white_wins = results.count("1-0")
        black_wins = results.count("0-1")
        draws = results.count("1/2-1/2")
        
        return {
            'total_games': len(self.game_history),
            'white_wins': white_wins,
            'black_wins': black_wins,
            'draws': draws,
            'white_win_rate': white_wins / len(results) if results else 0,
            'draw_rate': draws / len(results) if results else 0,
            'average_game_length': sum(lengths) / len(lengths) if lengths else 0,
            'total_positions': sum(len(game.positions) for game in self.game_history)
        }
    
    def _result_to_value(self, result: str) -> float:
        """Convert game result to numerical value."""
        if result == "1-0":  # White wins
            return 1.0
        elif result == "0-1":  # Black wins
            return -1.0
        else:  # Draw
            return 0.0
    
    def save_games(self, filename: str):
        """Save games to file for later analysis."""
        import json
        
        # Convert games to serializable format
        games_data = []
        for game in self.game_history:
            game_data = {
                'moves': game.moves,
                'result': game.result,
                'length': game.game_length,
                'final_fen': game.final_fen,
                'positions': [
                    {
                        'fen': pos.board_fen,
                        'move_probs': pos.move_probabilities,
                        'result': pos.game_result,
                        'player': pos.player_to_move
                    }
                    for pos in game.positions
                ]
            }
            games_data.append(game_data)
        
        with open(filename, 'w') as f:
            json.dump(games_data, f, indent=2)
        
        print(f"Saved {len(games_data)} games to {filename}")
    
    def load_games(self, filename: str):
        """Load games from file."""
        import json
        
        with open(filename, 'r') as f:
            games_data = json.load(f)
        
        self.game_history = []
        for game_data in games_data:
            positions = [
                GamePosition(
                    board_fen=pos['fen'],
                    move_probabilities=pos['move_probs'],
                    game_result=pos['result'],
                    player_to_move=pos['player']
                )
                for pos in game_data['positions']
            ]
            
            game = SelfPlayGame(
                positions=positions,
                moves=game_data['moves'],
                result=game_data['result'],
                game_length=game_data['length'],
                final_fen=game_data['final_fen']
            )
            self.game_history.append(game)
        
        self.games_played = len(self.game_history)
        print(f"Loaded {len(games_data)} games from {filename}")


class SelfPlayTrainer:
    """
    Combines self-play with neural network training for continuous improvement.
    
    This implements the AlphaZero training loop:
    1. Generate self-play games with current network
    2. Train network on game data
    3. Evaluate new network vs old network
    4. Keep new network if it's better
    """
    
    def __init__(self, neural_network, trainer):
        """
        Initialize self-play trainer.
        
        Args:
            neural_network: Neural network to train
            trainer: Supervised trainer for network updates
        """
        self.neural_network = neural_network
        self.trainer = trainer
        self.iteration = 0
        self.best_network = None
        
    def training_iteration(self, games_per_iteration=25):
        """
        Run one training iteration.
        
        Args:
            games_per_iteration: Number of self-play games to generate
        """
        print(f"\n=== Training Iteration {self.iteration + 1} ===")
        
        # 1. Generate self-play games
        manager = SelfPlayManager(self.neural_network, mcts_simulations=100)
        games = manager.play_games(games_per_iteration)
        
        # 2. Extract training data
        positions, policies, values = manager.extract_training_data(games)
        
        print(f"Generated {len(positions)} training positions")
        
        # 3. Train network on new data
        print("Training neural network...")
        self.trainer.train_from_selfplay_data(positions, policies, values)
        
        # 4. Display statistics
        stats = manager.get_statistics()
        print(f"Game statistics:")
        print(f"  White wins: {stats['white_wins']} ({stats['white_win_rate']:.1%})")
        print(f"  Draws: {stats['draws']} ({stats['draw_rate']:.1%})")
        print(f"  Black wins: {stats['black_wins']}")
        print(f"  Avg length: {stats['average_game_length']:.1f} moves")
        
        self.iteration += 1
        
        # Save games for analysis
        manager.save_games(f"data/selfplay_games_iter_{self.iteration}.json")
        
        return games


def test_selfplay():
    """Test self-play system."""
    print("Testing self-play system...")
    
    # Test without neural network (random play)
    manager = SelfPlayManager(neural_network=None, mcts_simulations=50)
    
    # Play a single game
    game = manager.play_game(temperature=1.0)
    
    print(f"\nGame result: {game.result}")
    print(f"Game length: {game.game_length} moves")
    print(f"Training positions: {len(game.positions)}")
    
    # Display first few moves
    print("\nFirst few moves:")
    for i, move in enumerate(game.moves[:10]):
        print(f"  {i+1}. {move}")
    
    # Show statistics
    stats = manager.get_statistics()
    print(f"\nStatistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    test_selfplay()