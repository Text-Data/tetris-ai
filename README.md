# Tetris AI (Neuroevolution)

An AI bot for Tetris built with PyTorch, Pygame, and a genetic algorithm.

## Architecture

- `tetris_core.py` — shared game engine, board heuristics (lines cleared, holes, bumpiness, aggregate height), font resolver, and executable-relative asset paths.
- `train_tetris.py` — neuroevolution trainer (`POP_SIZE = 50`, 3 games per agent) using `ProcessPoolExecutor` and automatic GPU/DirectML/CPU fallback.
- `watch_bot.py` — visual inference player loading the highest-scoring weights.
- `app.py` — cross-platform CLI menu launcher.

## Quick Start

### Pre-built Releases (Windows & Linux)

Download the latest binaries from **Releases**:

- **Windows:** Run `TetrisAI.exe`.
- **Linux:**

```bash
chmod +x TetrisAI-linux
./TetrisAI-linux
```

### Run from Source

1. Clone and enter the repository:

```bash
git clone git@github.com:Text-Data/tetris-ai.git
cd tetris-ai
```

2. Install dependencies:
   - **Windows:** `pip install -r requirements.txt`
   - **Linux:** `pip install torch pygame numpy`

3. Start the launcher:

```bash
python app.py
```
