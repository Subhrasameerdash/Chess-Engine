"""
Main entry point for the Learning Chess Engine

This module provides different ways to run the engine:
- UCI mode for chess GUIs
- Interactive mode for testing
- Analysis mode for position evaluation
"""

import sys
import argparse
import chess
from .board import ChessBoard, run_perft_suite
from .evaluation import Evaluator, test_evaluator
from .search import SearchEngine, test_search_engine
from .uci import UCIEngine


def interactive_mode():
    """Interactive mode for testing and playing."""
    print("Learning Chess Engine - Interactive Mode")
    print("Commands: move <move>, eval, search, perft <depth>, display, quit")
    print()
    
    board = ChessBoard()
    evaluator = Evaluator()
    search_engine = SearchEngine(evaluator)
    
    print(board.display())
    
    while True:
        try:
            command = input(f"{'White' if board.get_turn() else 'Black'} to move> ").strip()
            
            if not command:
                continue
            
            parts = command.split()
            cmd = parts[0].lower()
            
            if cmd == 'quit' or cmd == 'q':
                break
            
            elif cmd == 'move' or cmd == 'm':
                if len(parts) > 1:
                    try:
                        move = chess.Move.from_uci(parts[1])
                        if board.make_move(move):
                            print(f"\nMove played: {move}")
                            print(board.display())
                            
                            if board.is_game_over():
                                result = board.get_result()
                                print(f"Game over: {result}")
                        else:
                            print("Illegal move!")
                    except ValueError:
                        print("Invalid move format! Use UCI notation (e.g., e2e4)")
                else:
                    print("Usage: move <move>")
            
            elif cmd == 'eval' or cmd == 'e':
                evaluation = evaluator.evaluate(board)
                print(f"Evaluation: {evaluation:+d} centipawns")
                
                white_mat, black_mat = board.get_material_count()
                print(f"Material: White {white_mat}, Black {black_mat}")
            
            elif cmd == 'search' or cmd == 's':
                print("Searching...")
                result = search_engine.search(board, depth=5, max_time=10.0)
                
                print(f"Best move: {result.best_move}")
                print(f"Evaluation: {result.evaluation:+d} centipawns")
                print(f"Depth: {result.depth}")
                print(f"Nodes: {result.nodes_searched}")
                print(f"Time: {result.time_elapsed:.2f}s")
                
                if result.principal_variation:
                    pv_str = ' '.join(str(move) for move in result.principal_variation[:5])
                    print(f"Principal variation: {pv_str}")
            
            elif cmd == 'perft':
                depth = 5
                if len(parts) > 1:
                    try:
                        depth = int(parts[1])
                    except ValueError:
                        print("Invalid depth!")
                        continue
                
                from .board import perft
                import time
                
                print(f"Running perft({depth})...")
                start_time = time.time()
                nodes = perft(board, depth)
                elapsed = time.time() - start_time
                
                print(f"Nodes: {nodes}")
                print(f"Time: {elapsed:.3f}s")
                print(f"NPS: {nodes/elapsed:.0f}")
            
            elif cmd == 'display' or cmd == 'd':
                print(board.display())
                print(f"FEN: {board.get_fen()}")
                print(f"Turn: {'White' if board.get_turn() else 'Black'}")
                
                if board.is_check():
                    print("Check!")
                
                legal_moves = board.get_legal_moves()
                print(f"Legal moves ({len(legal_moves)}): {' '.join(str(m) for m in legal_moves[:10])}")
            
            elif cmd == 'undo' or cmd == 'u':
                if board.unmake_move():
                    print("Move undone")
                    print(board.display())
                else:
                    print("No moves to undo")
            
            elif cmd == 'help' or cmd == 'h':
                print("Commands:")
                print("  move <move>  - Make a move (UCI notation)")
                print("  eval         - Evaluate current position")
                print("  search       - Search for best move")
                print("  perft <d>    - Run perft test")
                print("  display      - Show board and position info")
                print("  undo         - Undo last move")
                print("  quit         - Exit")
            
            else:
                print(f"Unknown command: {cmd}. Type 'help' for commands.")
        
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")


def analysis_mode(fen: str):
    """Analyze a specific position."""
    print(f"Analyzing position: {fen}")
    
    try:
        board = ChessBoard(fen)
        evaluator = Evaluator()
        search_engine = SearchEngine(evaluator)
        
        print(board.display())
        print()
        
        # Evaluate position
        evaluation = evaluator.evaluate(board)
        print(f"Static evaluation: {evaluation:+d} centipawns")
        
        # Material count
        white_mat, black_mat = board.get_material_count()
        print(f"Material balance: White {white_mat} - Black {black_mat} = {white_mat - black_mat:+d}")
        
        # Search for best move
        print("\nSearching...")
        result = search_engine.search(board, depth=6, max_time=30.0)
        
        print(f"\nSearch results:")
        print(f"Best move: {result.best_move}")
        print(f"Evaluation: {result.evaluation:+d} centipawns")
        print(f"Depth: {result.depth}")
        print(f"Nodes searched: {result.nodes_searched}")
        print(f"Time: {result.time_elapsed:.2f}s")
        print(f"NPS: {result.nodes_searched / result.time_elapsed:.0f}")
        
        if result.principal_variation:
            pv_str = ' '.join(str(move) for move in result.principal_variation)
            print(f"Principal variation: {pv_str}")
    
    except Exception as e:
        print(f"Error analyzing position: {e}")


def test_mode():
    """Run all tests."""
    print("Running test suite...")
    
    print("\n1. Testing perft (move generation):")
    run_perft_suite()
    
    print("\n2. Testing evaluation:")
    test_evaluator()
    
    print("\n3. Testing search:")
    test_search_engine()
    
    print("\nTest suite completed!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Learning Chess Engine')
    parser.add_argument('--mode', choices=['uci', 'interactive', 'analysis', 'test'],
                       default='uci', help='Engine mode')
    parser.add_argument('--fen', type=str, help='FEN position for analysis mode')
    
    args = parser.parse_args()
    
    if args.mode == 'uci':
        print("Learning Chess Engine - UCI Mode")
        engine = UCIEngine()
        engine.main_loop()
    
    elif args.mode == 'interactive':
        interactive_mode()
    
    elif args.mode == 'analysis':
        if args.fen:
            analysis_mode(args.fen)
        else:
            print("Analysis mode requires --fen parameter")
            sys.exit(1)
    
    elif args.mode == 'test':
        test_mode()


if __name__ == "__main__":
    main()