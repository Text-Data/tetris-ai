# Tetris AI (Neuroevolution)

![Demo](demo.gif)

An AI bot for Tetris trained from scratch using a **genetic algorithm** and a lightweight neural network built with **PyTorch**. The graphical interface is implemented using **Pygame**.

## How It Works

Before every move, the bot simulates all possible drop positions and rotations for the current tetromino (`get_next_states`). Each resulting board state is evaluated using 4 heuristic features:
1. **Lines cleared** — the number of lines cleared by the move.
2. **Holes** — the number of empty cells covered by at least one block above them.
3. **Bumpiness** — the sum of absolute height differences between adjacent columns.
4. **Aggregate height** — the total height of all columns combined.

These 4 values are fed into a feedforward neural network (`4 -> 32 -> 1` with a `ReLU` activation), which outputs a single score representing the desirability of the board state. The bot selects the action with the highest predicted score.

### Training Process
* A population of **50 agents** (`POP_SIZE = 50`) is initialized, with each agent playing **3 games** per generation to reduce luck variance.
* The top performers ("elites") advance directly to the next generation, while the remaining population is generated through weight crossover and decaying random mutations.
* Training is accelerated using CPU multiprocessing (`ProcessPoolExecutor`) for state simulation and GPU acceleration via `torch-directml` for inference.

## Project Structure

* `app.py` — interactive CLI menu to launch either the AI demo or training mode.
* `train_tetris.py` — trains the population using neuroevolution, renders the top-performing bot in real time, and saves training checkpoints.
* `watch_bot.py` — runs a visual demo of the pre-trained model playing Tetris.
* `best_overall.pth` — saved weights of the highest-scoring agent achieved during training.
* `requirements.txt` — required Python dependencies.

## Installation & Usage

### Option 1: Pre-built Binaries (No Python Required)

Download the latest release from the **Releases** section on the right:

- **Windows:** extract `TetrisAI.exe` (and `best_overall.pth`) from the release archive and run `TetrisAI.exe`.
- **Linux:** download `TetrisAI-linux`, make it executable, and run it:

    chmod +x TetrisAI-linux
    ./TetrisAI-linux

### Option 2: Run from Source

1. **Clone the repository:**

    git clone git@github.com:Text-Data/tetris-ai.git
    cd tetris-ai

2. **Install dependencies:**

- **Windows:**

    pip install -r requirements.txt

- **Linux:**

    pip install torch pygame numpy

*(On Linux, `torch-directml` is not needed — standard CPU `torch` is sufficient for both `watch_bot.py` and `train_tetris.py`.)*

3. **Launch interactive menu (recommended):**

    python app.py

4. **Or run scripts individually:**

- `python watch_bot.py` — watch the trained AI play (`ESC` to restart).
- `python train_tetris.py` — train from scratch or resume from a checkpoint (`R` to toggle rendering, `S` to save progress).
