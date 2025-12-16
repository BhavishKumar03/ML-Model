"""Train an MLP policy to play Snake using a simple genetic algorithm.

Usage:
    python train.py --generations 100 --population 100

This script will save the best weights to `models/best_weights.json` and export a JS file `web/weights.js` that the frontend can load.
"""
import argparse
import json
import os
import random
import math
from copy import deepcopy

import numpy as np
from snake_env import SnakeGame


class MLP:
    def __init__(self, layer_sizes, weights_flat=None):
        self.sizes = layer_sizes
        self.shapes = []
        for i in range(len(layer_sizes) - 1):
            self.shapes.append((layer_sizes[i + 1], layer_sizes[i]))
        if weights_flat is None:
            # initialize small random weights
            self.ws = [np.random.randn(*s) * 0.5 for s in self.shapes]
            self.bs = [np.random.randn(s[0]) * 0.1 for s in self.shapes]
        else:
            self.ws, self.bs = self._unflatten(weights_flat)

    def forward(self, x):
        a = np.array(x, dtype=float)
        for i in range(len(self.ws) - 1):
            a = np.maximum(0, self.ws[i].dot(a) + self.bs[i])  # ReLU
        # last layer: linear then choose argmax
        out = self.ws[-1].dot(a) + self.bs[-1]
        return out

    def act(self, state):
        out = self.forward(state)
        return int(np.argmax(out))  # 0,1,2

    def flatten(self):
        flat = np.concatenate([w.flatten() for w in self.ws] + [b.flatten() for b in self.bs])
        return flat

    def _unflatten(self, flat):
        flat = np.array(flat)
        ws = []
        bs = []
        idx = 0
        for s in self.shapes:
            sz = s[0] * s[1]
            w = flat[idx:idx + sz].reshape(s)
            idx += sz
            ws.append(w)
        for s in self.shapes:
            bsz = s[0]
            b = flat[idx:idx + bsz]
            idx += bsz
            bs.append(b)
        return ws, bs


def evaluate(weights_flat, env_kwargs, arch, eval_episodes=3):
    """Return mean fitness for the given weights. Fitness: score*1000 + steps survived."""
    mlp = MLP(arch, weights_flat=weights_flat)
    total = 0.0
    for _ in range(eval_episodes):
        env = SnakeGame(**env_kwargs)
        env.reset()
        done = False
        steps = 0
        while not done:
            s = env.get_state()
            a = mlp.act(s)
            _, r, done = env.step(a)
            steps += 1
        total += env.get_score() * 1000 + steps
    return total / eval_episodes


def crossover(a, b):
    # simple average crossover
    return 0.5 * (a + b)


def mutate(weights, rate=0.1, scale=0.5):
    noise = np.random.randn(*weights.shape) * scale
    mask = np.random.rand(*weights.shape) < rate
    new = weights + noise * mask
    return new


def save_weights_js(ws_flat, arch, out_path):
    # write a JS file with const WEIGHTS = { flat: [...], arch: [...] }
    obj = {
        "flat": ws_flat.tolist(),
        "arch": arch,
    }
    js = "const WEIGHTS = %s;\n" % json.dumps(obj)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(js)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--population", type=int, default=60)
    parser.add_argument("--eval_episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=str, default="models/best_weights.json")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs("models", exist_ok=True)
    os.makedirs("web", exist_ok=True)

    # architecture (input size updated to match new state features)
    arch = [10, 16, 16, 3]
    sample = MLP(arch)
    weight_size = sample.flatten().shape[0]

    # initialize population
    pop = [MLP(arch).flatten() for _ in range(args.population)]

    env_kwargs = {"width": 20, "height": 20, "max_steps": 500}

    best = None
    best_f = -1e9
    for gen in range(args.generations):
        scores = []
        for i, ind in enumerate(pop):
            f = evaluate(ind, env_kwargs, arch, eval_episodes=args.eval_episodes)
            scores.append((f, ind))
        scores.sort(key=lambda x: -x[0])
        if scores[0][0] > best_f:
            best_f = scores[0][0]
            best = scores[0][1].copy()
        # print progress
        print(f"Gen {gen+1}/{args.generations} best fitness: {scores[0][0]:.2f} score approx: {scores[0][0]//1000}")

        # selection: top 20%
        survivors = [ind for (_, ind) in scores[: max(2, args.population // 5)]]
        new_pop = []
        # keep elites
        new_pop.extend(survivors)

        while len(new_pop) < args.population:
            a = random.choice(survivors)
            b = random.choice(survivors)
            child = crossover(a, b)
            child = mutate(child, rate=0.08, scale=0.3)
            new_pop.append(child)

        pop = new_pop

    # save best
    out_data = {"flat": best.tolist(), "arch": arch}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_data, f)
    print("Saved best weights to", args.out)

    # export a JS weights file for the frontend
    save_weights_js(np.array(best), arch, "web/weights.js")
    print("Exported JS weights to web/weights.js")


if __name__ == "__main__":
    main()
