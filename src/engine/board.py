"""
Board Representation and Move Generation

This module handles chess board representation using the python-chess library,
which provides robust move generation, validation, and game state management.
"""

import chess
import chess.engine
import chess.pgn
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ChessBoard:
    """
    Chess board wrapper around python-chess.Board with additional functionality
    for engine integration and position analysis.
    """
    
    def __init__(self, fen: Optional[str] = None):
        """
        Initialize chess board.
        
        Args:
            fen: FEN string for custom position, None for starting position
        """
        if fen:
            self.board = chess.Board(fen)
        else:
            self.board = chess.Board()
        
        self.move_history: List[chess.Move] = []
    
    def copy(self) -> 'ChessBoard':
        """Create a deep copy of the current board state."""
        new_board = ChessBoard()
        new_board.board = self.board.copy()
        new_board.move_history = self.move_history.copy()
        return new_board
    
    def make_move(self, move: chess.Move) -> bool:
        """
        Make a move on the board.
        
        Args:
            move: The move to make
            
        Returns:
            True if move was legal and made, False otherwise
        """
        try:
            if move in self.board.legal_moves:
                self.board.push(move)
                self.move_history.append(move)
                return True
            return False
        except Exception as e:
            logger.error(f"Error making move {move}: {e}")
            return False
    
    def unmake_move(self) -> bool:
        """
        Undo the last move.
        
        Returns:
            True if a move was undone, False if no moves to undo
        """
        try:
            if self.board.move_stack:
                move = self.board.pop()
                if self.move_history:
                    self.move_history.pop()
                return True
            return False
        except Exception as e:
            logger.error(f"Error unmaking move: {e}")
            return False
    
    def get_legal_moves(self) -> List[chess.Move]:
        """Get list of all legal moves in current position."""
        return list(self.board.legal_moves)
    
    def is_game_over(self) -> bool:
        """Check if the game is over (checkmate, stalemate, or draw)."""
        return self.board.is_game_over()
    
    def get_result(self) -> str:
        """
        Get game result.
        
        Returns:
            "1-0" for white win, "0-1" for black win, "1/2-1/2" for draw
        """
        if self.board.is_checkmate():
            return "0-1" if self.board.turn else "1-0"
        elif (self.board.is_stalemate() or 
              self.board.is_insufficient_material() or
              self.board.is_seventyfive_moves() or
              self.board.is_fivefold_repetition()):
            return "1/2-1/2"
        return "*"  # Game in progress
    
    def get_fen(self) -> str:
        """Get FEN string of current position."""
        return self.board.fen()
    
    def get_turn(self) -> bool:
        """Get whose turn it is. True for white, False for black."""
        return self.board.turn
    
    def is_check(self) -> bool:
        """Check if current player is in check."""
        return self.board.is_check()
    
    def is_checkmate(self) -> bool:
        """Check if current position is checkmate."""
        return self.board.is_checkmate()
    
    def is_stalemate(self) -> bool:
        """Check if current position is stalemate."""
        return self.board.is_stalemate()
    
    def get_piece_at(self, square: int) -> Optional[chess.Piece]:
        """Get piece at given square (0-63)."""
        return self.board.piece_at(square)
    
    def get_board_array(self) -> List[List[str]]:
        """
        Get 8x8 array representation of the board.
        
        Returns:
            2D list where each cell contains piece symbol or empty string
        """
        board_array = []
        for rank in range(8):
            row = []
            for file in range(8):
                square = chess.square(file, 7 - rank)  # Convert to chess.py format
                piece = self.board.piece_at(square)
                row.append(piece.symbol() if piece else '')
            board_array.append(row)
        return board_array
    
    def display(self) -> str:
        """Get ASCII representation of the board."""
        return str(self.board)
    
    def get_material_count(self) -> Tuple[int, int]:
        """
        Get material count for both sides.
        
        Returns:
            Tuple of (white_material, black_material) in centipawns
        """
        from ..config import PIECE_VALUES
        
        white_material = 0
        black_material = 0
        
        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece:
                value = PIECE_VALUES.get(piece.symbol().upper(), 0)
                if piece.color == chess.WHITE:
                    white_material += value
                else:
                    black_material += value
        
        return white_material, black_material
    
    def count_pieces(self) -> dict:
        """
        Count all pieces on the board.
        
        Returns:
            Dictionary with piece counts
        """
        piece_count = {
            'white_pawns': len(self.board.pieces(chess.PAWN, chess.WHITE)),
            'white_knights': len(self.board.pieces(chess.KNIGHT, chess.WHITE)),
            'white_bishops': len(self.board.pieces(chess.BISHOP, chess.WHITE)),
            'white_rooks': len(self.board.pieces(chess.ROOK, chess.WHITE)),
            'white_queens': len(self.board.pieces(chess.QUEEN, chess.WHITE)),
            'black_pawns': len(self.board.pieces(chess.PAWN, chess.BLACK)),
            'black_knights': len(self.board.pieces(chess.KNIGHT, chess.BLACK)),
            'black_bishops': len(self.board.pieces(chess.BISHOP, chess.BLACK)),
            'black_rooks': len(self.board.pieces(chess.ROOK, chess.BLACK)),
            'black_queens': len(self.board.pieces(chess.QUEEN, chess.BLACK)),
        }
        
        piece_count['total_pieces'] = sum(piece_count.values())
        return piece_count
    
    def is_endgame(self) -> bool:
        """
        Determine if position is in endgame phase.
        
        Simple heuristic: endgame when both sides have <= 13 points of material
        excluding kings and pawns.
        """
        piece_counts = self.count_pieces()
        
        white_minor = (piece_counts['white_knights'] * 3 + 
                      piece_counts['white_bishops'] * 3 +
                      piece_counts['white_rooks'] * 5 +
                      piece_counts['white_queens'] * 9)
        
        black_minor = (piece_counts['black_knights'] * 3 + 
                      piece_counts['black_bishops'] * 3 +
                      piece_counts['black_rooks'] * 5 +
                      piece_counts['black_queens'] * 9)
        
        return white_minor <= 13 and black_minor <= 13


def perft(board: ChessBoard, depth: int) -> int:
    """
    Performance test (perft) - count leaf nodes at given depth.
    Used for testing move generation correctness.
    
    Args:
        board: Chess board to test
        depth: Depth to search
        
    Returns:
        Number of leaf nodes found
    """
    if depth == 0:
        return 1
    
    count = 0
    for move in board.get_legal_moves():
        board.make_move(move)
        count += perft(board, depth - 1)
        board.unmake_move()
    
    return count


def run_perft_suite():
    """
    Run standard perft test suite to verify move generation.
    
    These are well-known positions with verified node counts.
    """
    test_positions = [
        # Starting position
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", [
            (1, 20), (2, 400), (3, 8902), (4, 197281)
        ]),
        # Kiwipete position
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", [
            (1, 48), (2, 2039), (3, 97862)
        ]),
    ]
    
    print("Running perft test suite...")
    all_passed = True
    
    for fen, tests in test_positions:
        print(f"\nTesting position: {fen}")
        board = ChessBoard(fen)
        
        for depth, expected in tests:
            actual = perft(board, depth)
            passed = actual == expected
            status = "PASS" if passed else "FAIL"
            print(f"  Depth {depth}: {actual:>8} nodes (expected {expected:>8}) [{status}]")
            
            if not passed:
                all_passed = False
    
    print(f"\nPerft suite result: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    return all_passed


if __name__ == "__main__":
    # Test basic functionality
    print("Testing ChessBoard class...")
    
    # Create board and make some moves
    board = ChessBoard()
    print("Starting position:")
    print(board.display())
    
    # Make a move
    moves = board.get_legal_moves()
    print(f"\nLegal moves: {len(moves)}")
    
    # Test e2-e4
    e4_move = chess.Move.from_uci("e2e4")
    if board.make_move(e4_move):
        print(f"\nAfter e2-e4:")
        print(board.display())
        
        # Test material count
        white_mat, black_mat = board.get_material_count()
        print(f"Material: White {white_mat}, Black {black_mat}")
        
        # Test piece count
        pieces = board.count_pieces()
        print(f"Pieces on board: {pieces}")
    
    # Run perft tests
    print("\n" + "="*50)
    run_perft_suite()