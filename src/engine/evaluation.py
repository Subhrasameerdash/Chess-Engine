"""
Position Evaluation Module

Implements classical chess position evaluation using material count,
piece-square tables, and positional factors.
"""

import chess
from typing import Dict, Tuple
from .board import ChessBoard
from ..config import PIECE_VALUES, PIECE_SQUARE_TABLES, PST_KING_ENDGAME


class Evaluator:
    """
    Chess position evaluator using classical techniques.
    
    Evaluation components:
    1. Material balance
    2. Piece-square table values  
    3. Pawn structure
    4. King safety
    5. Piece mobility
    """
    
    def __init__(self):
        self.piece_values = PIECE_VALUES
        self.pst = PIECE_SQUARE_TABLES
    
    def evaluate(self, board: ChessBoard) -> int:
        """
        Evaluate position from white's perspective.
        
        Args:
            board: Position to evaluate
            
        Returns:
            Evaluation in centipawns (positive = white advantage)
        """
        if board.is_checkmate():
            # Massive bonus/penalty for checkmate
            return -9999 if board.get_turn() else 9999
        
        if board.is_stalemate() or board.board.is_insufficient_material():
            return 0  # Draw
        
        score = 0
        
        # Material and piece-square tables
        score += self._evaluate_material_and_position(board)
        
        # Pawn structure
        score += self._evaluate_pawn_structure(board)
        
        # King safety
        score += self._evaluate_king_safety(board)
        
        # Piece mobility
        score += self._evaluate_mobility(board)
        
        # Development bonus (early game)
        score += self._evaluate_development(board)
        
        return score
    
    def _evaluate_material_and_position(self, board: ChessBoard) -> int:
        """Evaluate material balance and piece positioning."""
        score = 0
        is_endgame = board.is_endgame()
        
        for square in chess.SQUARES:
            piece = board.board.piece_at(square)
            if piece is None:
                continue
            
            piece_type = piece.symbol().upper()
            piece_value = self.piece_values.get(piece_type, 0)
            
            # Get piece-square table value
            pst_value = 0
            if piece_type in self.pst:
                # For black pieces, flip the square vertically
                pst_square = square if piece.color == chess.WHITE else (square ^ 56)
                
                if piece_type == 'K' and is_endgame:
                    # Use endgame king table
                    pst_value = PST_KING_ENDGAME[pst_square]
                else:
                    pst_value = self.pst[piece_type][pst_square]
            
            total_value = piece_value + pst_value
            
            if piece.color == chess.WHITE:
                score += total_value
            else:
                score -= total_value
        
        return score
    
    def _evaluate_pawn_structure(self, board: ChessBoard) -> int:
        """Evaluate pawn structure quality."""
        score = 0
        
        white_pawns = board.board.pieces(chess.PAWN, chess.WHITE)
        black_pawns = board.board.pieces(chess.PAWN, chess.BLACK)
        
        # Check for doubled pawns (penalty)
        score -= self._count_doubled_pawns(white_pawns) * 15
        score += self._count_doubled_pawns(black_pawns) * 15
        
        # Check for isolated pawns (penalty)
        score -= self._count_isolated_pawns(white_pawns) * 20
        score += self._count_isolated_pawns(black_pawns) * 20
        
        # Check for passed pawns (bonus)
        score += self._count_passed_pawns(white_pawns, black_pawns) * 30
        score -= self._count_passed_pawns(black_pawns, white_pawns) * 30
        
        return score
    
    def _count_doubled_pawns(self, pawns: chess.SquareSet) -> int:
        """Count doubled pawns on each file."""
        file_counts = [0] * 8
        
        for pawn_square in pawns:
            file = chess.square_file(pawn_square)
            file_counts[file] += 1
        
        return sum(max(0, count - 1) for count in file_counts)
    
    def _count_isolated_pawns(self, pawns: chess.SquareSet) -> int:
        """Count isolated pawns (no friendly pawns on adjacent files)."""
        occupied_files = set()
        
        for pawn_square in pawns:
            file = chess.square_file(pawn_square)
            occupied_files.add(file)
        
        isolated_count = 0
        for pawn_square in pawns:
            file = chess.square_file(pawn_square)
            has_neighbor = (file - 1 in occupied_files) or (file + 1 in occupied_files)
            if not has_neighbor:
                isolated_count += 1
        
        return isolated_count
    
    def _count_passed_pawns(self, friendly_pawns: chess.SquareSet, 
                           enemy_pawns: chess.SquareSet) -> int:
        """Count passed pawns (no enemy pawns can block promotion)."""
        passed_count = 0
        
        for pawn_square in friendly_pawns:
            file = chess.square_file(pawn_square)
            rank = chess.square_rank(pawn_square)
            
            # Check if pawn is passed
            is_passed = True
            for enemy_square in enemy_pawns:
                enemy_file = chess.square_file(enemy_square)
                enemy_rank = chess.square_rank(enemy_square)
                
                # Enemy pawn on same file or adjacent files
                if abs(enemy_file - file) <= 1:
                    # Check if enemy pawn is ahead (blocking promotion path)
                    if (rank < 4 and enemy_rank > rank) or (rank >= 4 and enemy_rank < rank):
                        is_passed = False
                        break
            
            if is_passed:
                passed_count += 1
        
        return passed_count
    
    def _evaluate_king_safety(self, board: ChessBoard) -> int:
        """Evaluate king safety."""
        score = 0
        
        # Simple king safety: penalty for exposed king in middle game
        if not board.is_endgame():
            white_king_square = board.board.king(chess.WHITE)
            black_king_square = board.board.king(chess.BLACK)
            
            # Penalty for king in center files (d, e) if not castled
            if white_king_square is not None:
                king_file = chess.square_file(white_king_square)
                king_rank = chess.square_rank(white_king_square)
                if 3 <= king_file <= 4 and king_rank < 2:  # King on d1-e2
                    score -= 30
            
            if black_king_square is not None:
                king_file = chess.square_file(black_king_square)
                king_rank = chess.square_rank(black_king_square)
                if 3 <= king_file <= 4 and king_rank > 5:  # King on d7-e8
                    score += 30
        
        return score
    
    def _evaluate_mobility(self, board: ChessBoard) -> int:
        """Evaluate piece mobility (number of legal moves)."""
        # Simple mobility: count legal moves for each side
        current_turn = board.get_turn()
        
        # Count moves for current player
        current_moves = len(board.get_legal_moves())
        
        # Switch turns and count opponent moves
        board.board.turn = not board.board.turn
        opponent_moves = len(list(board.board.legal_moves))
        board.board.turn = current_turn  # Restore turn
        
        mobility_score = (current_moves - opponent_moves) * 2
        
        # From white's perspective
        if not current_turn:  # Black to move
            mobility_score = -mobility_score
        
        return mobility_score
    
    def _evaluate_development(self, board: ChessBoard) -> int:
        """Evaluate piece development in opening."""
        score = 0
        move_count = len(board.move_history)
        
        # Only apply development bonus in opening (first 10 moves)
        if move_count > 20:
            return 0
        
        # Knights developed from starting squares
        white_knights = board.board.pieces(chess.KNIGHT, chess.WHITE)
        black_knights = board.board.pieces(chess.KNIGHT, chess.BLACK)
        
        # White knights not on b1, g1
        for square in white_knights:
            if square not in [chess.B1, chess.G1]:
                score += 15
        
        # Black knights not on b8, g8  
        for square in black_knights:
            if square not in [chess.B8, chess.G8]:
                score -= 15
        
        # Bishops developed
        white_bishops = board.board.pieces(chess.BISHOP, chess.WHITE)
        black_bishops = board.board.pieces(chess.BISHOP, chess.BLACK)
        
        for square in white_bishops:
            if square not in [chess.C1, chess.F1]:
                score += 10
        
        for square in black_bishops:
            if square not in [chess.C8, chess.F8]:
                score -= 10
        
        # Castling bonus
        if board.board.has_kingside_castling_rights(chess.WHITE):
            score += 5
        if board.board.has_queenside_castling_rights(chess.WHITE):
            score += 5
        if board.board.has_kingside_castling_rights(chess.BLACK):
            score -= 5
        if board.board.has_queenside_castling_rights(chess.BLACK):
            score -= 5
        
        return score
    
    def evaluate_move(self, board: ChessBoard, move: chess.Move) -> int:
        """
        Quick move evaluation for move ordering.
        
        Args:
            board: Current position
            move: Move to evaluate
            
        Returns:
            Move score (higher = better)
        """
        score = 0
        
        # Capture evaluation (MVV-LVA: Most Valuable Victim - Least Valuable Attacker)
        if board.board.is_capture(move):
            captured_piece = board.board.piece_at(move.to_square)
            attacking_piece = board.board.piece_at(move.from_square)
            
            if captured_piece and attacking_piece:
                victim_value = self.piece_values.get(captured_piece.symbol().upper(), 0)
                attacker_value = self.piece_values.get(attacking_piece.symbol().upper(), 0)
                score += victim_value * 10 - attacker_value
        
        # Promotion bonus
        if move.promotion:
            promotion_value = self.piece_values.get(
                chess.piece_symbol(move.promotion).upper(), 0
            )
            score += promotion_value
        
        # Check bonus
        board_copy = board.copy()
        if board_copy.make_move(move) and board_copy.is_check():
            score += 50
        
        return score


def test_evaluator():
    """Test the evaluation function on various positions."""
    evaluator = Evaluator()
    
    test_positions = [
        # Starting position (should be close to 0)
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "Starting position"),
        
        # White up a queen
        ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPPQPPP/RNB1KBNR b KQkq - 1 2", "White +Queen"),
        
        # Endgame position
        ("8/8/8/3k4/3K4/8/8/8 w - - 0 1", "King endgame"),
        
        # Scholar's mate threat
        ("rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3", "Scholar's mate setup"),
    ]
    
    print("Testing evaluator...")
    for fen, description in test_positions:
        board = ChessBoard(fen)
        eval_score = evaluator.evaluate(board)
        print(f"{description:20s}: {eval_score:+6d} centipawns")
        print(f"  {fen}")
        print()


if __name__ == "__main__":
    test_evaluator()