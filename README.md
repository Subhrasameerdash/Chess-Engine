# Python Learning Chess Engine (AlphaZero-inspired)

This project is a comprehensive learning chess engine written in Python, inspired by the principles of AlphaZero and Leela Chess Zero. It implements a full pipeline, starting from a classical chess engine and progressing to a self-learning system using neural networks and Monte Carlo Tree Search (MCTS).

The primary goal is to create an engine that can learn to play chess from scratch through self-play reinforcement learning. This repository documents the entire journey, from basic move generation to advanced AI training loops.

## Features

- **Classical Chess Engine**: A traditional bitboard-based engine featuring:

  - Alpha-Beta Pruning search algorithm.
  - Quiescence Search to mitigate the horizon effect.
  - Iterative Deepening for flexible time management.
  - A handcrafted evaluation function considering material, piece-square tables, pawn structure, and king safety.
  - Transposition Tables for caching previously evaluated positions.
  - Move ordering heuristics (MVV-LVA, Killer Moves).

- **Neural Network Architectures**: Multiple PyTorch-based models for position evaluation and policy prediction:

  - **Simple MLP**: A basic multi-layer perceptron.
  - **Convolutional Neural Network (CNN)**: A deeper network that processes the board as an image.
  - **AlphaZero-style ResNet**: A residual network architecture similar to the one used in AlphaZero.

- **Monte Carlo Tree Search (MCTS)**:

  - A robust MCTS implementation that uses the PUCT (Polynomial Upper Confidence Trees) algorithm.
  - Can be guided by the neural network's policy and value outputs for intelligent search.
  - Can also run with a default policy (random rollouts) without a neural network.

- **Reinforcement Learning Pipeline**:

  - **Self-Play**: The engine can play games against itself to generate high-quality training data.
  - **Supervised Training**: A training pipeline to train the neural network on datasets of existing games or data generated from self-play.
  - **Full Training Loop**: The system combines self-play data generation and training to continuously improve the neural network.

- **UCI Protocol Support**: Includes a basic implementation of the Universal Chess Interface (UCI) to allow the engine to communicate with standard chess GUIs.

## Project Architecture

The project is organized into a modular structure within the `src/` directory:

```
Chess-Engine/
├── src/
│   ├── engine/         # Core classical engine (board, search, evaluation)
│   ├── neural/         # Neural network architectures
│   ├── training/       # Supervised and self-play training pipelines
│   └── mcts/           # Monte Carlo Tree Search implementation
├── main.py             # Main script to demonstrate the full pipeline
├── requirements.txt    # Project dependencies
└── README.md           # This file
```

- `src/engine/`: Contains the core logic for the classical chess engine.
- `src/neural/`: Defines the neural network architectures.
- `src/training/`: Implements the training pipelines for supervised and self-play learning.
- `src/mcts/`: Contains the Monte Carlo Tree Search implementation.
- `main.py`: A demonstration script that runs through all the major phases of the project.

## How It Works: The Learning Pipeline

The engine is designed to follow a multi-phase learning process, as demonstrated in `main.py`.

#### Phase 1: Basic Classical Engine

A solid baseline is established with a classical alpha-beta engine. This ensures correct move generation (validated with `perft`) and a fundamental understanding of chess principles through a handcrafted evaluation function.

#### Phase 2: Supervised Learning

A neural network is trained on a dataset of chess positions. This can be a dataset of master games or, as in the demo, a synthetically generated dataset where positions are evaluated by the classical engine. This phase teaches the network the basics of position evaluation.

#### Phase 3: MCTS Integration

The trained neural network is integrated with the MCTS algorithm. The network provides two key outputs for a given position:

1.  **Policy Head**: A probability distribution over all possible moves, guiding the MCTS to explore more promising moves.
2.  **Value Head**: An evaluation of the position from [-1, 1], indicating the expected outcome of the game.

This allows the search to be much more intelligent and efficient than random rollouts.

#### Phase 4: Self-Play Reinforcement Learning

This is the core of the learning process. The MCTS-powered engine plays games against itself.

1.  **Play**: For each move, MCTS runs a number of simulations to decide on the best move.
2.  **Generate Data**: The game history is stored, including the final game result (win, loss, or draw).
3.  **Train**: The game data is used to train the neural network. The network learns to predict the MCTS move probabilities (policy) and the actual game outcomes (value).
4.  **Improve**: The newly trained network becomes the "brain" for the next generation of self-play games.

This cycle of playing, generating data, and training allows the engine to continuously improve its understanding of chess from scratch.

## Getting Started

### Prerequisites

- Python 3.8 or newer
- `pip` for package management

### Installation

1.  **Clone the repository:**

    ```sh
    git clone https://github.com/your-username/chess-engine.git
    cd chess-engine
    ```

2.  **Create and activate a virtual environment (recommended):**

    ```sh
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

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

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
