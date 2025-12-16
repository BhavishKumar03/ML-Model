# Web-Snake (AI-controlled with MLP)

This project demonstrates a Snake game that is played automatically by an AI using a simple Multi-Layer Perceptron (MLP). The training occurs in Python (numpy) with a simple genetic algorithm and the resulting weights are exported to the web frontend for visualization.

## Files
- `snake_env.py` - The Python snake environment used for training.
- `train.py` - Trainer script: MLP implementation (numpy) + simple genetic algorithm. Produces `models/best_weights.json` and `web/weights.js`.
- `web/` - Frontend: `index.html`, `style.css`, `game.js` (loads `weights.js`).

## Quick start
1. (Optional) Create a virtual environment and install requirements (only numpy is required):

   python -m venv .venv
   .\.venv\Scripts\activate
   pip install numpy

2. Train a model (default small run):

   python train.py --generations 40 --population 40

   This will save the best weights to `models/best_weights.json` and export `web/weights.js` (the trainer now includes reward shaping to encourage movement toward food).

3. Open `web/index.html` in your browser to see the AI play. If you want to run a local server instead, you can serve the `web/` directory (the demo uses a 20x20 grid). If you don't run training first, a small random demo weights file is included that allows the game to run immediately.

## Notes
- The training here is intentionally simple (genetic algorithm + MLP) to keep dependencies minimal and make the pipeline transparent. You can increase `--generations` and `--population` to improve agent performance.
- The frontend MLP implements the same architecture and uses the exported weights.

Enjoy! 
