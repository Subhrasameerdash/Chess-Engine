"""
Monte Carlo Tree Search Implementation

This module implements MCTS with neural network guidance, following the AlphaZero approach.
MCTS combines the policy and value predictions from neural networks with tree search
to select the best moves.
"""

import chess
import numpy as np
import math
import random
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from ..engine.board import ChessBoard
from ..config import C_PUCT, MCTS_SIMULATIONS


@dataclass
class MCTSNode:
    """
    Node in the MCTS tree.
    
    Each node represents a position and stores statistics about moves from that position.
    """
    # Position state
    board_fen: str
    parent: Optional['MCTSNode'] = None
    children: Dict[chess.Move, 'MCTSNode'] = None
    
    # MCTS statistics
    visit_count: int = 0
    total_value: float = 0.0
    prior_probability: float = 0.0
    
    # Game state
    is_terminal: bool = False
    terminal_value: Optional[float] = None
    
    def __post_init__(self):
        if self.children is None:
            self.children = {}
    
    def is_expanded(self) -> bool:
        """Check if node has been expanded (has children)."""
        return len(self.children) > 0
    
    def get_value(self) -> float:
        """Get average value of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count
    
    def get_ucb_score(self, c_puct: float = C_PUCT) -> float:
        """
        Calculate UCB (Upper Confidence Bound) score for node selection.
        
        Uses PUCT formula: Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
        where:
        - Q(s,a) is the average action value
        - P(s,a) is the prior probability from neural network
        - N(s) is parent visit count
        - N(s,a) is this node's visit count
        """
        if self.visit_count == 0:
            return float('inf')  # Unvisited nodes have highest priority
        
        parent_visits = self.parent.visit_count if self.parent else 1
        exploration_term = (c_puct * self.prior_probability * 
                          math.sqrt(parent_visits) / (1 + self.visit_count))
        
        return self.get_value() + exploration_term
    
    def select_best_child(self, c_puct: float = C_PUCT) -> Tuple[chess.Move, 'MCTSNode']:
        """Select child with highest UCB score."""
        best_move = None
        best_child = None
        best_score = float('-inf')
        
        for move, child in self.children.items():
            score = child.get_ucb_score(c_puct)
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child
        
        return best_move, best_child
    
    def backup(self, value: float):
        """
        Backup value through the tree to root.
        
        Args:
            value: Value to backup (from current player's perspective)
        """
        self.visit_count += 1
        self.total_value += value
        
        if self.parent is not None:
            # Flip value for parent (opponent's perspective)
            self.parent.backup(-value)


class MCTS:
    """
    Monte Carlo Tree Search implementation with neural network guidance.
    
    This follows the AlphaZero approach:
    1. Selection: traverse tree using UCB scores
    2. Expansion: add new node to tree
    3. Evaluation: use neural network to evaluate position
    4. Backup: propagate value up the tree
    """
    
    def __init__(self, neural_network=None):
        """
        Initialize MCTS.
        
        Args:
            neural_network: Neural network for position evaluation and move prediction
        """
        self.neural_network = neural_network
        self.root = None
        
    def search(self, board: ChessBoard, simulations: int = MCTS_SIMULATIONS) -> chess.Move:
        """
        Run MCTS to find the best move.
        
        Args:
            board: Current position
            simulations: Number of MCTS simulations to run
            
        Returns:
            Best move found by MCTS
        """
        # Initialize root node
        self.root = MCTSNode(board_fen=board.get_fen())
        
        # Check if position is terminal
        if board.is_game_over():
            legal_moves = board.get_legal_moves()
            return legal_moves[0] if legal_moves else None
        
        # Run simulations
        for _ in range(simulations):
            self._simulate(board.copy())
        
        # Select best move based on visit counts (exploitation)
        return self._select_final_move()
    
    def _simulate(self, board: ChessBoard):
        """Run a single MCTS simulation."""
        node = self.root
        path = [node]
        
        # 1. Selection: traverse tree until leaf node
        while node.is_expanded() and not node.is_terminal:
            move, node = node.select_best_child()
            board.make_move(move)
            path.append(node)
        
        # 2. Expansion and Evaluation
        if not node.is_terminal:
            if board.is_game_over():
                # Terminal position
                node.is_terminal = True
                node.terminal_value = self._get_terminal_value(board)
                value = node.terminal_value
            else:
                # Expand node and evaluate with neural network
                value = self._expand_and_evaluate(node, board)
        else:
            value = node.terminal_value
        
        # 3. Backup: propagate value up the tree
        # Value is from the perspective of the player to move at each node
        for i in range(len(path) - 1, -1, -1):
            path[i].backup(value if i % 2 == 0 else -value)
    
    def _expand_and_evaluate(self, node: MCTSNode, board: ChessBoard) -> float:
        """
        Expand node with all legal moves and evaluate position.
        
        Args:
            node: Node to expand
            board: Current board position
            
        Returns:
            Position value from neural network or fallback evaluation
        """
        legal_moves = board.get_legal_moves()
        
        if self.neural_network is not None:
            # Use neural network for evaluation and move priors
            policy, value = self._evaluate_with_network(board)
            
            # Create child nodes with neural network priors
            for move in legal_moves:
                move_index = self._move_to_index(move)
                prior = policy[move_index] if move_index < len(policy) else 0.001
                
                child_board = board.copy()
                child_board.make_move(move)
                
                child = MCTSNode(
                    board_fen=child_board.get_fen(),
                    parent=node,
                    prior_probability=prior
                )
                node.children[move] = child
            
            return value
        else:
            # Fallback: uniform priors and random evaluation
            uniform_prior = 1.0 / len(legal_moves) if legal_moves else 0.0
            
            for move in legal_moves:
                child_board = board.copy()
                child_board.make_move(move)
                
                child = MCTSNode(
                    board_fen=child_board.get_fen(),
                    parent=node,
                    prior_probability=uniform_prior
                )
                node.children[move] = child
            
            # Random evaluation between -1 and 1
            return random.uniform(-0.1, 0.1)
    
    def _evaluate_with_network(self, board: ChessBoard) -> Tuple[np.ndarray, float]:
        """
        Evaluate position with neural network.
        
        Args:
            board: Position to evaluate
            
        Returns:
            Tuple of (policy_probabilities, position_value)
        """
        if self.neural_network is None:
            # Fallback to uniform policy and neutral value
            legal_moves = board.get_legal_moves()
            policy = np.ones(4096) / 4096  # Uniform policy
            value = 0.0
            return policy, value
        
        # Encode board for neural network
        board_tensor = self._encode_board(board)
        
        # Get neural network predictions
        with torch.no_grad():
            output = self.neural_network(board_tensor.unsqueeze(0))
            
            # Handle different network architectures
            if isinstance(output, tuple) and len(output) == 2:
                # Dual-head network (policy + value)
                policy_logits, value_logits = output
                policy = torch.softmax(policy_logits, dim=1).squeeze().numpy()
                value = torch.tanh(value_logits).item()
            else:
                # Single-head network (value only)
                value = torch.tanh(output).item()
                # Use uniform policy for all legal moves
                legal_moves = board.get_legal_moves()
                policy = np.ones(4096) / 4096  # Uniform policy
        
        return policy, value
    
    def _encode_board(self, board: ChessBoard) -> 'torch.Tensor':
        """
        Encode board position for neural network input.
        
        Uses the same encoding as in neural/networks.py
        """
        import torch
        
        # 12 planes: 6 piece types × 2 colors
        planes = np.zeros((12, 8, 8), dtype=np.float32)
        
        piece_to_plane = {
            (chess.PAWN, chess.WHITE): 0,
            (chess.KNIGHT, chess.WHITE): 1,
            (chess.BISHOP, chess.WHITE): 2,
            (chess.ROOK, chess.WHITE): 3,
            (chess.QUEEN, chess.WHITE): 4,
            (chess.KING, chess.WHITE): 5,
            (chess.PAWN, chess.BLACK): 6,
            (chess.KNIGHT, chess.BLACK): 7,
            (chess.BISHOP, chess.BLACK): 8,
            (chess.ROOK, chess.BLACK): 9,
            (chess.QUEEN, chess.BLACK): 10,
            (chess.KING, chess.BLACK): 11,
        }
        
        for square in chess.SQUARES:
            piece = board.board.piece_at(square)
            if piece:
                plane_idx = piece_to_plane.get((piece.piece_type, piece.color))
                if plane_idx is not None:
                    row = 7 - chess.square_rank(square)  # Flip vertically
                    col = chess.square_file(square)
                    planes[plane_idx, row, col] = 1.0
        
        return torch.tensor(planes, dtype=torch.float32)
    
    def _move_to_index(self, move: chess.Move) -> int:
        """
        Convert chess move to neural network policy index.
        
        This is a simplified mapping. In practice, you'd want a more
        sophisticated encoding that maps all possible moves to indices.
        """
        # Simple encoding: from_square * 64 + to_square
        return move.from_square * 64 + move.to_square
    
    def _get_terminal_value(self, board: ChessBoard) -> float:
        """Get value for terminal position."""
        result = board.get_result()
        
        if result == "1-0":  # White wins
            return 1.0 if board.get_turn() else -1.0
        elif result == "0-1":  # Black wins
            return -1.0 if board.get_turn() else 1.0
        else:  # Draw
            return 0.0
    
    def _select_final_move(self) -> chess.Move:
        """
        Select final move based on visit counts.
        
        Returns move with highest visit count (most explored).
        """
        if not self.root.children:
            return None
        
        best_move = None
        best_visits = 0
        
        for move, child in self.root.children.items():
            if child.visit_count > best_visits:
                best_visits = child.visit_count
                best_move = move
        
        return best_move
    
    def get_move_probabilities(self, temperature: float = 1.0) -> Dict[chess.Move, float]:
        """
        Get move probabilities based on visit counts.
        
        Args:
            temperature: Temperature for move selection
                       - temperature = 0: deterministic (highest visits)
                       - temperature > 0: stochastic based on visit distribution
                       
        Returns:
            Dictionary mapping moves to probabilities
        """
        if not self.root.children:
            return {}
        
        # Get visit counts
        moves = list(self.root.children.keys())
        visits = [self.root.children[move].visit_count for move in moves]
        
        if temperature == 0.0:
            # Deterministic: select most visited
            best_idx = np.argmax(visits)
            probs = {move: 0.0 for move in moves}
            probs[moves[best_idx]] = 1.0
            return probs
        
        # Stochastic: probability proportional to visits^(1/temperature)
        visits = np.array(visits, dtype=np.float64)
        visits = np.power(visits, 1.0 / temperature)
        probs = visits / np.sum(visits)
        
        return {move: prob for move, prob in zip(moves, probs)}
    
    def get_search_info(self) -> Dict:
        """Get information about the search tree."""
        if not self.root:
            return {}
        
        total_visits = self.root.visit_count
        children_info = []
        
        for move, child in self.root.children.items():
            children_info.append({
                'move': move.uci(),
                'visits': child.visit_count,
                'value': child.get_value(),
                'prior': child.prior_probability,
                'visit_percentage': child.visit_count / total_visits if total_visits > 0 else 0
            })
        
        # Sort by visit count
        children_info.sort(key=lambda x: x['visits'], reverse=True)
        
        return {
            'total_simulations': total_visits,
            'root_value': self.root.get_value(),
            'children': children_info[:10]  # Top 10 moves
        }


def test_mcts():
    """Test MCTS implementation."""
    print("Testing MCTS...")
    
    # Test basic MCTS without neural network
    board = ChessBoard()
    mcts = MCTS()
    
    print("Running MCTS search (100 simulations)...")
    best_move = mcts.search(board, simulations=100)
    
    print(f"Best move found: {best_move}")
    
    # Get search information
    search_info = mcts.get_search_info()
    print(f"\nSearch info:")
    print(f"Total simulations: {search_info.get('total_simulations', 0)}")
    print(f"Root value: {search_info.get('root_value', 0):.3f}")
    
    print("\nTop moves:")
    for i, child_info in enumerate(search_info.get('children', [])[:5]):
        print(f"  {i+1}. {child_info['move']:6s} - "
              f"visits: {child_info['visits']:4d} "
              f"({child_info['visit_percentage']:5.1%}) - "
              f"value: {child_info['value']:+6.3f}")
    
    # Test move probabilities
    print("\nMove probabilities (temperature=1.0):")
    move_probs = mcts.get_move_probabilities(temperature=1.0)
    sorted_moves = sorted(move_probs.items(), key=lambda x: x[1], reverse=True)
    
    for move, prob in sorted_moves[:5]:
        print(f"  {move.uci():6s}: {prob:6.3f}")


if __name__ == "__main__":
    test_mcts()