# Tetris AI (Neuroevolution)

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

* `train_tetris.py` — trains the population using neuroevolution, renders the top-performing bot in real time, and saves training checkpoints.
* `watch_bot.py` — runs a visual demo of the pre-trained model playing Tetris.
* `best_overall.pth` — saved weights of the highest-scoring agent achieved during training.
* `requirements.txt` — required Python dependencies.

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone git@github.com:YOUR_USERNAME/YOUR_REPO_NAME.git
   cd YOUR_REPO_NAME
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: `torch-directml` is only required for `train_tetris.py` on Windows; `watch_bot.py` runs purely on standard CPU `torch`).*

3. **Watch the trained AI play:**
   ```bash
   python watch_bot.py
   ```
   *Controls:* Press `ESC` to restart the game.

4. **Train from scratch (or resume from a checkpoint):**
   ```bash
   python train_tetris.py
   ```
   *Controls:*
   * `R` — toggle rendering on/off (disabling rendering significantly speeds up training).
   * `S` — manually save current progress to `checkpoint.pth`.
