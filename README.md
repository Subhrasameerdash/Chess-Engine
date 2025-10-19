# Python Learning Chess Engine (AlphaZero-inspired)# Learning Chess Engine

This project is a comprehensive learning chess engine written in Python, inspired by the principles of AlphaZero and Leela Chess Zero. It implements a full pipeline, starting from a classical chess engine and progressing to a self-learning system using neural networks and Monte Carlo Tree Search (MCTS).A chess engine that learns through self-play and neural networks, following the principles outlined in AlphaZero and Leela Chess Zero.

The primary goal is to create an engine that can learn to play chess from scratch through self-play reinforcement learning. This repository documents the entire journey, from basic move generation to advanced AI training loops.## Project Structure

## Features```

Chess Engine/

- **Classical Chess Engine**: A traditional bitboard-based engine featuring:├── src/

  - Alpha-Beta Pruning search algorithm.│ ├── engine/ # Core chess engine (search, evaluation)

  - Quiescence Search to mitigate the horizon effect.│ ├── neural/ # Neural network architectures

  - Iterative Deepening for flexible time management.│ ├── training/ # Training pipelines and data handling

  - A handcrafted evaluation function considering material, piece-square tables, pawn structure, and king safety.│ ├── mcts/ # Monte Carlo Tree Search implementation

  - Transposition Tables for caching previously evaluated positions.│ └── utils/ # Utility functions

  - Move ordering heuristics (MVV-LVA, Killer Moves).├── tests/ # Unit tests

├── data/ # Training data and game databases

- **Neural Network Architectures**: Multiple PyTorch-based models for position evaluation and policy prediction:├── models/ # Saved neural network models

  - **Simple MLP**: A basic multi-layer perceptron.└── scripts/ # Training and evaluation scripts

  - **Convolutional Neural Network (CNN)**: A deeper network that processes the board as an image.```

  - **AlphaZero-style ResNet**: A residual network architecture similar to the one used in AlphaZero.

## Development Phases

- **Monte Carlo Tree Search (MCTS)**:

  - A robust MCTS implementation that uses the PUCT (Polynomial Upper Confidence Trees) algorithm.### Phase 1: Foundation (Weeks 1-2)

  - Can be guided by the neural network's policy and value outputs for intelligent search.

  - Can also run with a default policy (random rollouts) without a neural network.- [x] Project structure setup

- [ ] Basic board representation using python-chess

- **Reinforcement Learning Pipeline**:- [ ] Simple evaluation function

  - **Self-Play**: The engine can play games against itself to generate high-quality training data.- [ ] Minimax with alpha-beta pruning

  - **Supervised Training**: A training pipeline to train the neural network on datasets of existing games or data generated from self-play.- [ ] Perft testing for move generation validation

  - **Full Training Loop**: The system combines self-play data generation and training to continuously improve the neural network.

### Phase 2: Basic Engine (Weeks 3-4)

- **UCI Protocol Support**: Includes a basic implementation of the Universal Chess Interface (UCI) to allow the engine to communicate with standard chess GUIs.

- [ ] UCI protocol implementation

## Project Architecture- [ ] Move ordering optimizations

- [ ] Quiescence search

The project is organized into a modular structure within the `src/` directory:- [ ] Basic testing infrastructure

- `src/engine/`: Contains the core logic for the classical chess engine, including board representation (`board.py`), evaluation (`evaluation.py`), and search algorithms (`search.py`).### Phase 3: Neural Networks (Weeks 5-8)

- `src/neural/`: Defines the neural network architectures (`networks.py`).

- `src/training/`: Implements the training pipelines, including supervised learning (`supervised.py`) and the self-play reinforcement learning loop (`selfplay.py`).- [ ] Board encoding for neural networks

- `src/mcts/`: Contains the Monte Carlo Tree Search implementation (`mcts.py`).- [ ] CNN/ResNet architecture design

- `main.py`: A demonstration script that runs through all the major phases of the project, from testing the basic engine to running a self-play training loop.- [ ] Supervised learning from Lichess games

- `requirements.txt`: A list of all Python dependencies for the project.- [ ] Network evaluation integration

## How It Works: The Learning Pipelin

The engine is designed to follow a multi-phase learning process, demonstrated in `main.py`.- [ ] Monte Carlo Tree Search

- [ ] Self-play data generation

#### Phase 1: Basic Classical Engine- [ ] Reinforcement learning pipeline

A solid baseline is established with a classical alpha-beta engine. This ensures correct move generation (validated with `perft`) and a fundamental understanding of chess principles through a handcrafted evaluation function.- [ ] Continuous improvement system

#### Phase 2: Supervised Learning## Quick Start

A neural network is trained on a dataset of chess positions. This can be a dataset of master games or, as in the demo, a synthetically generated dataset where positions are evaluated by the classical engine. This phase teaches the network the basics of position evaluation and move priorities.

1. Install dependencies:

#### Phase 3: MCTS Integration

The trained neural network is integrated with the MCTS algorithm. The network provides two key outputs for a given position:```bash

1.  **Policy Head**: A probability distribution over all possible moves, guiding the MCTS to explore more promising moves.pip install -r requirements.txt

2.  **Value Head**: An evaluation of the position from [-1, 1], indicating the expected outcome of the game.```

This allows the search to be much more intelligent and efficient than random rollouts.2. Run basic engine test:

#### Phase 4: Self-Play Reinforcement Learning```bash

This is the core of the learning process. The MCTS-powered engine plays games against itself.python -m src.engine.main

1.  **Play**: For each move, MCTS runs a number of simulations to decide on the best move.```

2.  **Generate Data**: The game history is stored, including the final game result (win, loss, or draw).

3.  **Train**: The game data is used to train the neural network. The network learns to predict the MCTS move probabilities (policy) and the actual game outcomes (value).3. Train neural network:

4.  **Improve**: The newly trained network becomes the "brain" for the next generation of self-play games.

```bash

This cycle of playing, generating data, and training allows the engine to continuously improve its understanding of chess from scratch.python -m src.training.train_supervised

```

## Getting Started

## Architecture Overview

### Prerequisites

- Python 3.8 or newerThe engine combines classical search algorithms with modern deep learning:

- `pip` for package management

- **Classical Engine**: Minimax search with alpha-beta pruning for tactical accuracy

### Installation- **Neural Network**: CNN for position evaluation and move prediction

- **MCTS**: Monte Carlo Tree Search for intelligent move selection

1.  **Clone the repository:**- **Self-Play**: Reinforcement learning through games against itself

    ````sh

    git clone https://github.com/your-username/chess-engine.git## Performance Goals

    cd chess-engine

    ```- **Beginner Level**: 1500 Elo (after basic implementation)
    ````

- **Club Level**: 2000 Elo (with neural network evaluation)

2.  **Create and activate a virtual environment (recommended):**- **Expert Level**: 2400+ Elo (with self-play training)

    ````sh

    python -m venv venv## Resources

    # On Windows

    .\venv\Scripts\activate- Chess Programming Wiki: https://www.chessprogramming.org/

    # On macOS/Linux- Leela Chess Zero: https://lczero.org/

    source venv/bin/activate- Stockfish Source: https://github.com/official-stockfish/Stockfish

    ```- AlphaZero Paper: https://arxiv.org/abs/1712.01815

    ````

3.  **Install the dependencies:**
    ```sh
    pip install -r requirements.txt
    ```

## Usage

To see a full demonstration of the entire pipeline, run the `main.py` script:

```sh
python main.py
```

This script will:

1.  Test the basic classical engine's move generation and search.
2.  Create and train a simple neural network.
3.  Demonstrate MCTS both with and without the neural network.
4.  Run a few self-play games and train the network on the generated data.

## Future Work

The current implementation provides a solid foundation. Future development could include:

- Training on large-scale game databases (e.g., Lichess Elite Database).
- Implementing a full AlphaZero-style training loop with model comparison and promotion.
- Adding opening books and endgame tablebases to enhance performance.
- Optimizing performance-critical components by porting them to C++ or using `numba`.
- Scaling up training to use GPUs for faster neural network iteration.
- Improving the neural network architecture and input features (e.g., move history, repetition counters).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
