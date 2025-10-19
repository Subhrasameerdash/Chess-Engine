"""
UCI (Universal Chess Interface) Protocol Implementation

This module implements the UCI protocol for communication with chess GUIs
and testing frameworks like Cutechess-cli.
"""

import sys
import threading
import time
import chess
from typing import Optional
from .board import ChessBoard
from .search import SearchEngine
from .evaluation import Evaluator
from ..config import ENGINE_NAME, ENGINE_VERSION, ENGINE_AUTHOR, DEFAULT_MOVE_TIME


class UCIEngine:
    """
    UCI-compatible chess engine interface.
    
    Handles communication with chess GUIs using the UCI protocol.
    """
    
    def __init__(self):
        """Initialize UCI engine."""
        self.board = ChessBoard()
        self.evaluator = Evaluator()
        self.search_engine = SearchEngine(self.evaluator)
        
        # UCI options
        self.options = {
            'Hash': 64,           # Transposition table size in MB
            'Threads': 1,         # Number of search threads
            'MultiPV': 1,         # Number of principal variations
            'Contempt': 0,        # Contempt factor
        }
        
        # Search parameters
        self.searching = False
        self.search_thread: Optional[threading.Thread] = None
        
        # Debug mode
        self.debug = False
    
    def main_loop(self):
        """Main UCI command loop."""
        while True:
            try:
                command = input().strip()
                if command:
                    self._process_command(command)
            except EOFError:
                break
            except KeyboardInterrupt:
                break
    
    def _process_command(self, command: str):
        """Process a single UCI command."""
        if self.debug:
            self._log(f"Received: {command}")
        
        parts = command.split()
        if not parts:
            return
        
        cmd = parts[0].lower()
        
        if cmd == 'uci':
            self._handle_uci()
        elif cmd == 'debug':
            self._handle_debug(parts)
        elif cmd == 'isready':
            self._handle_isready()
        elif cmd == 'setoption':
            self._handle_setoption(parts)
        elif cmd == 'register':
            self._handle_register()
        elif cmd == 'ucinewgame':
            self._handle_ucinewgame()
        elif cmd == 'position':
            self._handle_position(parts)
        elif cmd == 'go':
            self._handle_go(parts)
        elif cmd == 'stop':
            self._handle_stop()
        elif cmd == 'ponderhit':
            self._handle_ponderhit()
        elif cmd == 'quit':
            self._handle_quit()
        elif cmd == 'perft':
            self._handle_perft(parts)
        elif cmd == 'eval':
            self._handle_eval()
        elif cmd == 'd':
            self._handle_display()
        else:
            if self.debug:
                self._log(f"Unknown command: {cmd}")
    
    def _handle_uci(self):
        """Handle 'uci' command - engine identification."""
        print(f"id name {ENGINE_NAME} {ENGINE_VERSION}")
        print(f"id author {ENGINE_AUTHOR}")
        
        # Engine options
        print("option name Hash type spin default 64 min 1 max 1024")
        print("option name Threads type spin default 1 min 1 max 8")
        print("option name MultiPV type spin default 1 min 1 max 10")
        print("option name Contempt type spin default 0 min -100 max 100")
        
        print("uciok")
    
    def _handle_debug(self, parts: list):
        """Handle 'debug' command."""
        if len(parts) > 1:
            self.debug = parts[1].lower() == 'on'
    
    def _handle_isready(self):
        """Handle 'isready' command."""
        print("readyok")
    
    def _handle_setoption(self, parts: list):
        """Handle 'setoption' command."""
        if len(parts) >= 5 and parts[1].lower() == 'name':
            option_name = parts[2]
            if len(parts) >= 5 and parts[3].lower() == 'value':
                option_value = ' '.join(parts[4:])
                
                if option_name in self.options:
                    try:
                        # Convert to appropriate type
                        if option_name in ['Hash', 'Threads', 'MultiPV', 'Contempt']:
                            self.options[option_name] = int(option_value)
                        else:
                            self.options[option_name] = option_value
                        
                        if self.debug:
                            self._log(f"Set option {option_name} = {option_value}")
                    except ValueError:
                        if self.debug:
                            self._log(f"Invalid value for option {option_name}: {option_value}")
    
    def _handle_register(self):
        """Handle 'register' command."""
        # Engine is free, no registration needed
        pass
    
    def _handle_ucinewgame(self):
        """Handle 'ucinewgame' command."""
        self.board = ChessBoard()
        self.search_engine = SearchEngine(self.evaluator)
        if self.debug:
            self._log("New game started")
    
    def _handle_position(self, parts: list):
        """Handle 'position' command."""
        if len(parts) < 2:
            return
        
        if parts[1] == 'startpos':
            self.board = ChessBoard()
            moves_start = 2
        elif parts[1] == 'fen':
            # Find 'moves' keyword or end of FEN
            moves_start = 2
            fen_parts = []
            
            for i in range(2, len(parts)):
                if parts[i] == 'moves':
                    moves_start = i
                    break
                fen_parts.append(parts[i])
            else:
                moves_start = len(parts)
            
            fen = ' '.join(fen_parts)
            try:
                self.board = ChessBoard(fen)
            except ValueError as e:
                if self.debug:
                    self._log(f"Invalid FEN: {fen}, error: {e}")
                return
        else:
            return
        
        # Apply moves
        if moves_start < len(parts) and parts[moves_start] == 'moves':
            for move_str in parts[moves_start + 1:]:
                try:
                    move = chess.Move.from_uci(move_str)
                    if not self.board.make_move(move):
                        if self.debug:
                            self._log(f"Illegal move: {move_str}")
                        break
                except ValueError:
                    if self.debug:
                        self._log(f"Invalid move format: {move_str}")
                    break
    
    def _handle_go(self, parts: list):
        """Handle 'go' command - start searching."""
        if self.searching:
            self._handle_stop()
        
        # Parse go parameters
        search_params = self._parse_go_params(parts)
        
        # Start search in separate thread
        self.searching = True
        self.search_thread = threading.Thread(
            target=self._search_thread,
            args=(search_params,)
        )
        self.search_thread.start()
    
    def _parse_go_params(self, parts: list) -> dict:
        """Parse 'go' command parameters."""
        params = {
            'depth': None,
            'nodes': None,
            'movetime': None,
            'wtime': None,
            'btime': None,
            'winc': None,
            'binc': None,
            'movestogo': None,
            'infinite': False,
            'ponder': False,
        }
        
        i = 1
        while i < len(parts):
            cmd = parts[i].lower()
            
            if cmd in ['depth', 'nodes', 'movetime', 'wtime', 'btime', 'winc', 'binc', 'movestogo']:
                if i + 1 < len(parts):
                    try:
                        params[cmd] = int(parts[i + 1])
                        i += 2
                    except ValueError:
                        i += 1
                else:
                    i += 1
            elif cmd in ['infinite', 'ponder']:
                params[cmd] = True
                i += 1
            else:
                i += 1
        
        return params
    
    def _search_thread(self, params: dict):
        """Search thread function."""
        try:
            # Determine search parameters
            max_depth = params.get('depth', 8)
            max_time = self._calculate_time_limit(params)
            
            if self.debug:
                self._log(f"Starting search: depth={max_depth}, time={max_time}")
            
            # Perform search
            result = self.search_engine.search(
                self.board,
                depth=max_depth,
                max_time=max_time
            )
            
            if result.best_move and self.searching:
                print(f"bestmove {result.best_move}")
        
        except Exception as e:
            if self.debug:
                self._log(f"Search error: {e}")
            print("bestmove 0000")  # Null move
        
        finally:
            self.searching = False
    
    def _calculate_time_limit(self, params: dict) -> float:
        """Calculate time limit for search."""
        if params.get('infinite'):
            return float('inf')
        
        if params.get('movetime'):
            return params['movetime'] / 1000.0
        
        # Time control calculation
        our_time = params.get('wtime' if self.board.get_turn() else 'btime', 0)
        our_inc = params.get('winc' if self.board.get_turn() else 'binc', 0)
        moves_to_go = params.get('movestogo', 30)
        
        if our_time > 0:
            # Allocate time: base time / moves + increment
            base_time = our_time / max(moves_to_go, 1)
            total_time = base_time + our_inc * 0.8  # Use 80% of increment
            return max(total_time / 1000.0, 0.1)  # Convert to seconds, minimum 0.1s
        
        return DEFAULT_MOVE_TIME / 1000.0
    
    def _handle_stop(self):
        """Handle 'stop' command."""
        if self.searching:
            self.search_engine.cancel_search()
            self.searching = False
            
            if self.search_thread and self.search_thread.is_alive():
                self.search_thread.join(timeout=1.0)
    
    def _handle_ponderhit(self):
        """Handle 'ponderhit' command."""
        # Convert ponder search to normal search
        pass
    
    def _handle_quit(self):
        """Handle 'quit' command."""
        self._handle_stop()
        sys.exit(0)
    
    def _handle_perft(self, parts: list):
        """Handle 'perft' command (non-UCI extension for testing)."""
        from .board import perft
        
        depth = 5
        if len(parts) > 1:
            try:
                depth = int(parts[1])
            except ValueError:
                pass
        
        start_time = time.time()
        nodes = perft(self.board, depth)
        elapsed = time.time() - start_time
        
        print(f"Perft {depth}: {nodes} nodes in {elapsed:.3f}s ({nodes/elapsed:.0f} nps)")
    
    def _handle_eval(self):
        """Handle 'eval' command (non-UCI extension)."""
        evaluation = self.evaluator.evaluate(self.board)
        print(f"Evaluation: {evaluation:+d} centipawns")
        
        # Show material balance
        white_mat, black_mat = self.board.get_material_count()
        print(f"Material: White {white_mat}, Black {black_mat}")
        
        # Show piece counts
        pieces = self.board.count_pieces()
        print(f"Pieces: {pieces}")
    
    def _handle_display(self):
        """Handle 'd' command (non-UCI extension to display board)."""
        print(self.board.display())
        print(f"FEN: {self.board.get_fen()}")
        print(f"Turn: {'White' if self.board.get_turn() else 'Black'}")
        
        if self.board.is_check():
            print("Check!")
        
        legal_moves = self.board.get_legal_moves()
        print(f"Legal moves ({len(legal_moves)}): {' '.join(str(m) for m in legal_moves[:10])}")
    
    def _log(self, message: str):
        """Log debug message."""
        print(f"info string {message}", flush=True)


def main():
    """Main entry point for UCI engine."""
    engine = UCIEngine()
    engine.main_loop()


if __name__ == "__main__":
    main()