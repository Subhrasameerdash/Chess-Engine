"""
Chess Search Engine

Implements minimax algorithm with alpha-beta pruning, iterative deepening,
quiescence search, and move ordering for tactical chess play.
"""

import chess
import time
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from .board import ChessBoard
from .evaluation import Evaluator
from ..config import DEFAULT_SEARCH_DEPTH, MAX_SEARCH_DEPTH, QUIESCENCE_MAX_DEPTH


@dataclass
class SearchResult:
    """Result of a search operation."""
    best_move: Optional[chess.Move]
    evaluation: int
    depth: int
    nodes_searched: int
    time_elapsed: float
    principal_variation: List[chess.Move]


class TranspositionTable:
    """
    Transposition table for storing previously evaluated positions.
    Uses Zobrist hashing for position identification.
    """
    
    def __init__(self, size_mb: int = 64):
        """
        Initialize transposition table.
        
        Args:
            size_mb: Size of table in megabytes
        """
        # Estimate entries: ~24 bytes per entry
        self.max_entries = (size_mb * 1024 * 1024) // 24
        self.table: Dict[int, dict] = {}
    
    def store(self, board_hash: int, depth: int, evaluation: int, 
              move: Optional[chess.Move], node_type: str):
        """
        Store position evaluation in table.
        
        Args:
            board_hash: Hash of the board position
            depth: Search depth for this evaluation
            evaluation: Position evaluation
            move: Best move found
            node_type: 'exact', 'lower', or 'upper'
        """
        if len(self.table) >= self.max_entries:
            # Simple replacement: remove random entry
            key_to_remove = next(iter(self.table))
            del self.table[key_to_remove]
        
        self.table[board_hash] = {
            'depth': depth,
            'evaluation': evaluation,
            'move': move,
            'type': node_type
        }
    
    def probe(self, board_hash: int, depth: int, alpha: int, beta: int) -> Optional[dict]:
        """
        Look up position in table.
        
        Args:
            board_hash: Hash of position to look up
            depth: Current search depth
            alpha: Alpha bound
            beta: Beta bound
            
        Returns:
            Stored evaluation data if usable, None otherwise
        """
        if board_hash not in self.table:
            return None
        
        entry = self.table[board_hash]
        
        # Only use if stored depth >= current depth
        if entry['depth'] < depth:
            return None
        
        eval_score = entry['evaluation']
        node_type = entry['type']
        
        # Check if stored bound is useful
        if node_type == 'exact':
            return entry
        elif node_type == 'lower' and eval_score >= beta:
            return entry
        elif node_type == 'upper' and eval_score <= alpha:
            return entry
        
        return None


class SearchEngine:
    """
    Chess search engine using minimax with alpha-beta pruning.
    """
    
    def __init__(self, evaluator: Optional[Evaluator] = None):
        """
        Initialize search engine.
        
        Args:
            evaluator: Position evaluator (creates default if None)
        """
        self.evaluator = evaluator if evaluator else Evaluator()
        self.transposition_table = TranspositionTable()
        
        # Search statistics
        self.nodes_searched = 0
        self.start_time = 0
        self.max_time = float('inf')
        self.cancelled = False
        
        # Killer moves for move ordering
        self.killer_moves: List[List[Optional[chess.Move]]] = [
            [None, None] for _ in range(MAX_SEARCH_DEPTH + 1)
        ]
        
        # History heuristic
        self.history_table: Dict[Tuple[int, int], int] = {}
    
    def search(self, board: ChessBoard, depth: int = DEFAULT_SEARCH_DEPTH,
               max_time: float = float('inf')) -> SearchResult:
        """
        Search for best move using iterative deepening.
        
        Args:
            board: Position to search
            depth: Maximum depth to search
            max_time: Maximum time in seconds
            
        Returns:
            Search result with best move and evaluation
        """
        self.start_time = time.time()
        self.max_time = max_time
        self.nodes_searched = 0
        self.cancelled = False
        
        best_move = None
        best_eval = 0
        principal_variation = []
        
        # Iterative deepening
        for current_depth in range(1, depth + 1):
            if self._should_stop():
                break
            
            try:
                eval_score, move, pv = self._alpha_beta_root(
                    board, current_depth, -float('inf'), float('inf')
                )
                
                if not self.cancelled:
                    best_move = move
                    best_eval = eval_score
                    principal_variation = pv
                    
                    elapsed = time.time() - self.start_time
                    print(f"Depth {current_depth:2d}: {eval_score:+6d} cp, "
                          f"{self.nodes_searched:8d} nodes, "
                          f"{elapsed:.2f}s, move: {move}")
                
            except KeyboardInterrupt:
                break
        
        elapsed_time = time.time() - self.start_time
        
        return SearchResult(
            best_move=best_move,
            evaluation=best_eval,
            depth=current_depth - 1,
            nodes_searched=self.nodes_searched,
            time_elapsed=elapsed_time,
            principal_variation=principal_variation
        )
    
    def _alpha_beta_root(self, board: ChessBoard, depth: int, alpha: int, beta: int) -> Tuple[int, Optional[chess.Move], List[chess.Move]]:
        """
        Root node of alpha-beta search.
        
        Returns:
            Tuple of (evaluation, best_move, principal_variation)
        """
        legal_moves = board.get_legal_moves()
        if not legal_moves:
            return self.evaluator.evaluate(board), None, []
        
        # Order moves for better pruning
        ordered_moves = self._order_moves(board, legal_moves, depth)
        
        best_move = ordered_moves[0]
        best_eval = -float('inf')
        principal_variation = []
        
        for move in ordered_moves:
            if self._should_stop():
                break
            
            board.make_move(move)
            eval_score, pv = self._alpha_beta(board, depth - 1, -beta, -alpha, False)
            eval_score = -eval_score
            board.unmake_move()
            
            if eval_score > best_eval:
                best_eval = eval_score
                best_move = move
                principal_variation = [move] + pv
            
            alpha = max(alpha, eval_score)
            if alpha >= beta:
                break
        
        return best_eval, best_move, principal_variation
    
    def _alpha_beta(self, board: ChessBoard, depth: int, alpha: int, beta: int, is_quiescence: bool = False) -> Tuple[int, List[chess.Move]]:
        """
        Alpha-beta search implementation.
        
        Args:
            board: Current position
            depth: Remaining search depth
            alpha: Alpha bound (best for maximizing player)
            beta: Beta bound (best for minimizing player)
            is_quiescence: Whether this is quiescence search
            
        Returns:
            Tuple of (evaluation, principal_variation)
        """
        self.nodes_searched += 1
        
        if self._should_stop():
            return 0, []
        
        # Check for game end
        if board.is_game_over():
            return self.evaluator.evaluate(board), []
        
        # Transposition table lookup
        board_hash = hash(board.get_fen())
        tt_entry = self.transposition_table.probe(board_hash, depth, alpha, beta)
        if tt_entry:
            return tt_entry['evaluation'], []
        
        # Quiescence search at depth 0
        if depth <= 0:
            return self._quiescence_search(board, alpha, beta, 0), []
        
        legal_moves = board.get_legal_moves()
        if not legal_moves:
            return self.evaluator.evaluate(board), []
        
        # Order moves
        ordered_moves = self._order_moves(board, legal_moves, depth)
        
        best_eval = -float('inf')
        best_pv = []
        node_type = 'upper'  # Assume upper bound
        
        for move in ordered_moves:
            board.make_move(move)
            eval_score, pv = self._alpha_beta(board, depth - 1, -beta, -alpha, is_quiescence)
            eval_score = -eval_score
            board.unmake_move()
            
            if eval_score > best_eval:
                best_eval = eval_score
                best_pv = [move] + pv
            
            if eval_score >= beta:
                # Beta cutoff
                self._store_killer_move(move, depth)
                self._update_history(move, depth)
                
                # Store in transposition table
                self.transposition_table.store(board_hash, depth, beta, move, 'lower')
                return beta, []
            
            if eval_score > alpha:
                alpha = eval_score
                node_type = 'exact'
        
        # Store in transposition table
        self.transposition_table.store(board_hash, depth, best_eval, 
                                     ordered_moves[0] if ordered_moves else None, node_type)
        
        return best_eval, best_pv
    
    def _quiescence_search(self, board: ChessBoard, alpha: int, beta: int, depth: int) -> int:
        """
        Quiescence search to avoid horizon effect.
        
        Only searches captures and checks to reach a 'quiet' position.
        """
        self.nodes_searched += 1
        
        if depth > QUIESCENCE_MAX_DEPTH or self._should_stop():
            return self.evaluator.evaluate(board)
        
        # Stand-pat evaluation
        eval_score = self.evaluator.evaluate(board)
        
        if eval_score >= beta:
            return beta
        
        alpha = max(alpha, eval_score)
        
        # Generate capture moves
        capture_moves = []
        for move in board.get_legal_moves():
            if board.board.is_capture(move) or board.board.gives_check(move):
                capture_moves.append(move)
        
        if not capture_moves:
            return eval_score
        
        # Order captures by MVV-LVA
        capture_moves.sort(key=lambda m: self.evaluator.evaluate_move(board, m), reverse=True)
        
        for move in capture_moves:
            board.make_move(move)
            score = -self._quiescence_search(board, -beta, -alpha, depth + 1)
            board.unmake_move()
            
            if score >= beta:
                return beta
            
            alpha = max(alpha, score)
        
        return alpha
    
    def _order_moves(self, board: ChessBoard, moves: List[chess.Move], depth: int) -> List[chess.Move]:
        """
        Order moves for better alpha-beta pruning.
        
        Move ordering heuristics:
        1. Transposition table move
        2. Captures (MVV-LVA)
        3. Killer moves
        4. History heuristic
        5. Other moves
        """
        def move_score(move: chess.Move) -> int:
            score = 0
            
            # Transposition table move gets highest priority
            board_hash = hash(board.get_fen())
            if board_hash in self.transposition_table.table:
                tt_move = self.transposition_table.table[board_hash].get('move')
                if tt_move == move:
                    return 10000
            
            # Captures
            if board.board.is_capture(move):
                score += 1000 + self.evaluator.evaluate_move(board, move)
            
            # Killer moves
            if depth < len(self.killer_moves):
                if move in self.killer_moves[depth]:
                    score += 900
            
            # History heuristic
            move_key = (move.from_square, move.to_square)
            score += self.history_table.get(move_key, 0)
            
            # Promotions
            if move.promotion:
                score += 800
            
            # Checks
            board_copy = board.copy()
            if board_copy.make_move(move) and board_copy.is_check():
                score += 100
            
            return score
        
        return sorted(moves, key=move_score, reverse=True)
    
    def _store_killer_move(self, move: chess.Move, depth: int):
        """Store killer move for move ordering."""
        if depth < len(self.killer_moves):
            killers = self.killer_moves[depth]
            if killers[0] != move:
                killers[1] = killers[0]
                killers[0] = move
    
    def _update_history(self, move: chess.Move, depth: int):
        """Update history heuristic table."""
        move_key = (move.from_square, move.to_square)
        bonus = depth * depth
        self.history_table[move_key] = self.history_table.get(move_key, 0) + bonus
    
    def _should_stop(self) -> bool:
        """Check if search should be stopped."""
        if self.cancelled:
            return True
        
        elapsed = time.time() - self.start_time
        return elapsed >= self.max_time
    
    def cancel_search(self):
        """Cancel the current search."""
        self.cancelled = True


# Alias for backward compatibility
ChessEngine = SearchEngine


def test_search_engine():
    """Test the search engine on various positions."""
    evaluator = Evaluator()
    engine = SearchEngine(evaluator)
    
    test_positions = [
        # Tactical position: White has forced mate
        ("r1bqk2r/pppp1ppp/2n2n2/2b1p2Q/2B1P3/3P1N2/PPP2PPP/RNB1K2R w KQkq - 4 4", "Scholar's mate"),
        
        # Starting position
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "Starting position"),
        
        # Endgame position
        ("8/8/4k3/8/8/4K3/4P3/8 w - - 0 1", "King and pawn endgame"),
    ]
    
    print("Testing search engine...")
    
    for fen, description in test_positions:
        print(f"\n{description}:")
        print(f"FEN: {fen}")
        
        board = ChessBoard(fen)
        print(board.display())
        
        # Search for best move
        result = engine.search(board, depth=4, max_time=5.0)
        
        print(f"\nBest move: {result.best_move}")
        print(f"Evaluation: {result.evaluation:+d} centipawns")
        print(f"Depth: {result.depth}")
        print(f"Nodes: {result.nodes_searched}")
        print(f"Time: {result.time_elapsed:.2f}s")
        print(f"PV: {' '.join(str(move) for move in result.principal_variation[:5])}")


if __name__ == "__main__":
    test_search_engine()