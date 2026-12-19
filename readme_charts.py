"""Regenerate the README charts in assets/.

    python readme_charts.py

Same plot as the notebook's ``make_plot``: for each model position, every player's win rate
(5000 games per position, ties split, same seeds as the train.py evaluation).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lib.eval import ModelAgent, RandomAgent, evaluate_by_seat, random_baseline

N_GAMES = 5000
COLORS = ["#5f5fc1", "#d59000", "#3f9a6b", "#c4504c"]


def make_plot(winrate_data, title, path):
    winrates = np.transpose(np.array([[entry.rate for entry in sublist] for sublist in winrate_data]))
    fig, ax = plt.subplots(figsize=(8, 6))
    num_positions, num_players = winrates.shape
    x = np.arange(num_players)
    bar_width = 0.2
    for i in range(num_positions):
        ax.bar(x + i * bar_width, winrates[i], width=bar_width, label=f"Player {i}", color=COLORS[i])
    ax.set_xlabel("Model Position")
    ax.set_ylabel("Winrate")
    ax.set_title(title)
    ax.set_xticks(x + bar_width * (num_positions - 1) / 2)
    ax.set_xticklabels([str(i) for i in range(num_players)])
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    for players, model in [(2, "briscola_2p_self_2000k_s1"), (4, "briscola_4p_pool_2000k_s0")]:
        agent = ModelAgent.load(f"models/{model}.zip")
        by_seat = evaluate_by_seat(agent, lambda s: RandomAgent(s), players, N_GAMES, 1001)
        make_plot(by_seat, "Winrates by Model player position", f"assets/winrates_{players}p.png")
        make_plot([random_baseline(players, N_GAMES, 1000)], "All random policy", f"assets/random_{players}p.png")
        print(players, [[round(s.rate, 3) for s in row] for row in by_seat])


if __name__ == "__main__":
    main()
