import random
import numpy as np
import matplotlib.pyplot as plt

from go_search_problem import GoProblem
from agents import MCTSAgent

def get_midgame_state(num_random_moves: int = 6):
    #start from initial position and play a few random moves to get non-trivial state
    problem = GoProblem()
    state = problem.start_state.clone()
    for _ in range(num_random_moves):
        actions = problem.get_available_actions(state)
        #a avoid pass if possible
        non_pass = [a for a in actions if a < state.size * state.size]
        if non_pass:
            a = random.choice(non_pass)
        else:
            a = random.choice(actions)
        state = problem.transition(state, a)
    return problem, state

def run_mcts_and_collect(problem: GoProblem, state, time_limit: float = 1.0, c: float = np.sqrt(2)):
    # run mcts and collect visit counts and win rates for each action
    agent = MCTSAgent(c=c)
    best_action = agent.get_move(state, time_limit=time_limit)
    print("MCTS chose action:", best_action)

    root = agent.last_root
    if root is None:
        raise RuntimeError("MCTSAgent.last_root is None. Set in get_move?")

    size = state.size
    visits = np.zeros((size, size), dtype=float)
    winrate = np.zeros((size, size), dtype=float)

    for child in root.children:
        a =child.action
        if a is None:
            continue
        if a>=size*size:
            continue
        r, c = divmod(a, size)
        visits[r, c] =child.visits
        if child.visits > 0:
            winrate[r, c] = child.value/child.visits
    return visits, winrate

def plot_heatmaps(visits: np.ndarray, winrate: np.ndarray, out_file: str = "mcts_decision_heatmap.png"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # visits heatmap
    im0 = axes[0].imshow(visits, origin="lower")
    axes[0].set_title("MCTS visit count per move")
    axes[0].set_xlabel("Column")
    axes[0].set_ylabel("Row")
    plt.colorbar(im0, ax=axes[0])
    # win-rate heatmap
    im1 = axes[1].imshow(winrate, origin="lower", vmin=0.0, vmax=1.0)
    axes[1].set_title("MCTS estimated win rate per move")
    axes[1].set_xlabel("Column")
    axes[1].set_ylabel("Row")
    plt.colorbar(im1, ax=axes[1])
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    print(f"Saved figure to {out_file}")
    plt.close(fig)

if __name__ == "__main__":
    problem, state = get_midgame_state(num_random_moves=6)
    visits, winrate = run_mcts_and_collect(problem, state, time_limit=1.0, c=np.sqrt(2))
    plot_heatmaps(visits, winrate)
