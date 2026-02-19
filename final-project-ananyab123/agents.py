import random
import time
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Any, List, Dict

import numpy as np
import torch
from torch import nn

from go_search_problem import GoProblem, GoState, Action, HeuristicGoProblem
from heuristic_go_problems import GoProblemSimpleHeuristic, GoProblemLearnedHeuristic
from models import ValueNetwork, load_model
import math

MAXIMIZER = 0
MIMIZER = 1

def minimax(asp, cutoff_depth: float = float('inf')) -> Tuple[Action, dict[str, int]]:
    best_action: Optional[Action] = None
    stats: dict[str, int] = {
        'states_expanded': 0
    }

    # helper function to count expansion 
    def expanding(state: GoState):
        stats['states_expanded'] += 1
        return asp.get_available_actions(state)

    # helper for depth-limited minimax value with player 0 maximizing and player 1 minimizing
    def dlm_value(state: GoState, depth: int) -> float:
        if asp.is_terminal_state(state):
            return asp.get_result(state)
        if depth >= cutoff_depth:
            return asp.heuristic(state, MAXIMIZER)

        actions = expanding(state)
        if state.player_to_move() == MAXIMIZER:  # maximizer
            v = -math.inf
            for a in actions:
                v = max(v, dlm_value(asp.transition(state, a), depth + 1))
            return v
        else:  # minimizer
            v = math.inf
            for a in actions:
                v = min(v, dlm_value(asp.transition(state, a), depth + 1))
            return v
    root = asp.get_start_state()
    root_actions = expanding(root)

    if root.player_to_move() == MAXIMIZER:
        best_val = -math.inf
        for a in root_actions:
            v = dlm_value(asp.transition(root, a), 1)
            if (v > best_val) or (v == best_val and (best_action is None or a < best_action)):
                best_val, best_action = v, a
    else:
        best_val = math.inf
        for a in root_actions:
            v = dlm_value(asp.transition(root, a), 1)
            if (v < best_val) or (v == best_val and (best_action is None or a < best_action)):
                best_val, best_action = v, a

    return best_action, stats


def alpha_beta(asp, cutoff_depth: float = float('inf')) -> Tuple[Action, dict[str, int]]:
    
    best_action: Optional[Action] = None
    stats: dict[str, int] = {
        'states_expanded': 0  # Increase by 1 for every state transition
    }
    
    def expanding(state: GoState):
        stats['states_expanded'] += 1
        return asp.get_available_actions(state)

    def ab_value(state: GoState, depth: int, alpha: float, beta: float) -> float:
        if asp.is_terminal_state(state):
            return asp.get_result(state)
        if depth >= cutoff_depth:
        
            return asp.heuristic(state, MAXIMIZER)

        actions = expanding(state)
        if state.player_to_move() == MAXIMIZER:  # maximizer
            v = -math.inf
            for a in actions:
                v = max(v, ab_value(asp.transition(state, a), depth + 1, alpha, beta))
                if v >= beta:  
                    return v
                alpha = max(alpha, v)
            return v
        else:  # minimizer
            v = math.inf
            for a in actions:
                v = min(v, ab_value(asp.transition(state, a), depth + 1, alpha, beta))
                if v <= alpha:  
                    return v
                beta = min(beta, v)
            return v

    root = asp.get_start_state()
    alpha_val, beta_val = -math.inf, math.inf
    root_actions = expanding(root)

    # tiebreak at root yay
    if root.player_to_move() == MAXIMIZER:
        best_val = -math.inf
        for a in root_actions:
            v = ab_value(asp.transition(root, a), 1, alpha_val, beta_val)
            if (v > best_val) or (v == best_val and (best_action is None or a < best_action)):
                best_val, best_action = v, a
            alpha_val = max(alpha_val, best_val)
    else:
        best_val = math.inf
        for a in root_actions:
            v = ab_value(asp.transition(root, a), 1, alpha_val, beta_val)
            if (v < best_val) or (v == best_val and (best_action is None or a < best_action)):
                best_val, best_action = v, a
            beta_val = min(beta_val, best_val)
    
    return best_action, stats

class GameAgent(ABC):
    """Abstract base class for all Go game agents."""
    
    @abstractmethod
    def get_move(self, state: GoState, time_limit: float) -> Action:
        """Get the best move for the given state within the time limit.
        
        Args:
            state: Current game state
            time_limit: Maximum time in seconds to spend on this move
            
        Returns:
            Action index representing the chosen move
        """
        pass

    def reset(self):
        """Reset any internal state of the agent if necessary.
            Called after a new game is started.
        """
        pass


class RandomAgent(GameAgent):
    # An Agent that makes random moves

    def __init__(self):
        self.search_problem = GoProblem()

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        get random move for a given state
        """
        actions = self.search_problem.get_available_actions(game_state)
        return random.choice(actions)

    def __str__(self):
        return "RandomAgent"


class GreedyAgent(GameAgent):
    def __init__(self, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        get move of agent for given game state.
        Greedy agent looks one step ahead with the provided heuristic and chooses the best available action
        (Greedy agent does not consider remaining time)

        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        """
        # Create new GoSearchProblem with provided heuristic
        search_problem = self.search_problem

        # Player 0 is maximizing
        if game_state.player_to_move() == MAXIMIZER:
            best_value = -float('inf')
        else:
            best_value = float('inf')
        best_action = None

        # Get Available actions
        actions = search_problem.get_available_actions(game_state)

        # Compare heuristic of every reachable next state
        for action in actions:
            new_state = search_problem.transition(game_state, action)
            value = search_problem.heuristic(new_state, new_state.player_to_move())
            if game_state.player_to_move() == MAXIMIZER:
                if value > best_value:
                    best_value = value
                    best_action = action
            else:
                if value < best_value:
                    best_value = value
                    best_action = action

        # Return best available action
        return best_action

    def __str__(self):
        """
        Description of agent (Greedy + heuristic/search problem used)
        """
        return "GreedyAgent + " + str(self.search_problem)

#############################################
# 
#
# Part 1: Basic Adversarial Search Algorithms
#
#
#############################################

class MinimaxAgent(GameAgent):
    def __init__(self, depth_cutoff=1, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.depth = depth_cutoff
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using minimax algorithm

        MinimaxAgents should not consider time limit, they simply search to their specified depth_cutoff
        If your agent is running out of time, you should use a shorter cutoff depth
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 1: implement get_move method of MinimaxAgent
        asp = self.search_problem
        asp.set_start_state(game_state)

        best_action, stats = minimax(asp, cutoff_depth=self.depth)
        if best_action is None:
            actions = asp.get_available_actions(game_state)
            return random.choice(actions) if actions else 0

        return best_action

    def __str__(self):
        return f"MinimaxAgent w/ depth {self.depth} + " + str(self.search_problem)


class AlphaBetaAgent(GameAgent):
    def __init__(self, depth_cutoff=1, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.depth = depth_cutoff
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using alpha-beta algorithm

        AlphaBetaAgents should not consider time limit, they simply search to their specified depth_cutoff
        If your agent is running out of time, you should use a shorter cutoff depth

        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 1: implement get_move algorithm of AlphaBeta Agent
        asp = self.search_problem
        asp.set_start_state(game_state)

        best_action, stats = alpha_beta(asp, cutoff_depth=self.depth)

        if best_action is None:
            actions = asp.get_available_actions(game_state)
            return random.choice(actions) if actions else 0

        return best_action

    def __str__(self):
        return f"AlphaBeta w/ depth {self.depth} + " + str(self.search_problem)



def create_value_agent_from_model():
    """
    Create agent object from saved model. This (or other methods like this) will be how your agents will be created in gradescope and in the final tournament.
    """

    model_path = "value_model.pt"
    # TODO: Update number of features for your own encoding size
    
    feature_size = 89
    model = load_model(model_path, ValueNetwork(feature_size))

    heuristic_search_problem = GoProblemLearnedHeuristic(model)


    # TODO: Try with other heuristic agents (IDS/AB/Minimax)
    learned_agent = GreedyAgent(heuristic_search_problem)
    #learned_agent = MinimaxAgent(depth_cutoff=3, search_problem=heuristic_search_problem)
    #learned_agent = AlphaBetaAgent(depth_cutoff =4, search_problem=heuristic_search_problem)

    return learned_agent



################################################
#
# Part 2: Advanced Adversarial Search Algorithms
#
################################################

class IterativeDeepeningAgent(GameAgent):
    def __init__(self, cutoff_time=1, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.cutoff_time = cutoff_time
        self.search_problem = search_problem

    def get_move(self, game_state, time_limit):
        """
        Get move of agent for given game state using iterative deepening algorithm (+ alpha-beta).
        Iterative deepening is a search algorithm that repeatedly searches for a solution to a problem,
        increasing the depth of the search with each iteration.

        The advantage of iterative deepening is that you can stop the search based on the time limit, rather than depth.
        The recommended approach is to modify your implementation of Alpha-beta to stop when the time limit is reached
        and run IDS on that modified version.

        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 2: implement get_move algorithm of IterativeDeepeningAgent
        asp =self.search_problem
        asp.set_start_state(game_state)

        start_time =time.time()
        time_budget =min(time_limit, self.cutoff_time)
        time_budget =max(0.05, time_budget)
        deadline =start_time+time_budget*0.98

        root = asp.get_start_state()
        root_actions = asp.get_available_actions(root)
        if not root_actions:
            return 0  
        best_action_overall = None

        def timed_ab_value(state, depth, max_depth, alpha, beta):
            # check time gang
            if time.time() >= deadline:
                return 0.0, True
            # terminal state 
            if asp.is_terminal_state(state):
                return asp.get_result(state), False
            if depth >= max_depth:
                return asp.heuristic(state, MAXIMIZER), False
            actions = asp.get_available_actions(state)
            if not actions:
                return asp.heuristic(state, MAXIMIZER), False

            player = state.player_to_move()

            if player== MAXIMIZER:
                value =-math.inf
                for a in actions:
                    child =asp.transition(state, a)
                    child_val, timed_out =timed_ab_value(child, depth + 1, max_depth, alpha, beta)
                    if timed_out:
                        return 0.0, True
                    value = max(value, child_val)
                    alpha = max(alpha, value)
                    if alpha >= beta:  
                        break
                return value, False
            else:
                value = math.inf
                for a in actions:
                    child=asp.transition(state, a)
                    child_val, timed_out= timed_ab_value(child, depth +1, max_depth, alpha, beta)
                    if timed_out:
                        return 0.0, True
                    value = min(value, child_val)
                    beta = min(beta, value)
                    if alpha >= beta: 
                        break
                return value, False

        depth = 1
        while time.time() < deadline:
            best_action_this_depth = None
            timed_out = False
            player = root.player_to_move()
            if player==MAXIMIZER:
                best_val=-math.inf
            else:
                best_val=math.inf
            for a in root_actions:
                if time.time()>=deadline:
                    timed_out=True
                    break
                child = asp.transition(root, a)
                val, sub_timed_out=timed_ab_value(
                    child,
                    depth=1,
                    max_depth=depth,
                    alpha=-math.inf,
                    beta=math.inf
                )

                if sub_timed_out:
                    timed_out = True
                    break
                if player == MAXIMIZER:
                    if (val > best_val) or (val == best_val and (best_action_this_depth is None or a < best_action_this_depth)):
                        best_val = val
                        best_action_this_depth=a
                else:
                    if (val < best_val) or (val == best_val and (best_action_this_depth is None or a < best_action_this_depth)):
                        best_val = val
                        best_action_this_depth = a
            if not timed_out and best_action_this_depth is not None:
                best_action_overall = best_action_this_depth
                depth += 1  
            else:
                break
        if best_action_overall is None:
            best_action_overall = random.choice(root_actions)

        return best_action_overall

    def __str__(self):
        return f"IterativeDeepneing + " + str(self.search_problem)
    

class MCTSNode:
    def __init__(self, state, parent=None, children=None, action=None):
        # GameState for Node
        self.state = state

        # Parent (MCTSNode)
        self.parent = parent
        
        # Children List of MCTSNodes
        if children is None:
            children = []
        self.children = children
        
        # Number of times this node has been visited in tree search
        self.visits = 0
        
        # Value of node (number of times simulations from children results in black win)
        self.value = 0
        
        # Action that led to this node
        self.action = action

    def __hash__(self):
        """
        Hash function for MCTSNode is hash of state
        """
        return hash(self.state)
    
class MCTSAgent(GameAgent):
    def __init__(self, c=1):
        """
        Args: 
            c (float): exploration constant of UCT algorithm
        """
        super().__init__()
        self.c = c

        # Initialize Search problem
        self.search_problem = GoProblem()
        self.last_root: MCTSNode | None = None 

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using MCTS algorithm
        
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 2: Implement MCTS
        game = self.search_problem
        game.set_start_state(game_state)
        root_state =game.get_start_state()
        root = MCTSNode(root_state, parent=None, children=[], action=None)
        self.last_root = root  

        # time budget (min with 1s, at least 0.1s)
        start_time = time.time()
        raw_budget = max(0.1, min(time_limit, 1.0))
        deadline = start_time + 0.95 * raw_budget

        # if no legal moves, pass orr return 0
        root_actions = game.get_available_actions(root_state)
        if not root_actions:
            return 0

        # helpers
        def uct_score(parent: MCTSNode, child: MCTSNode) -> float:
            if child.visits == 0:
                return float('inf')
            exploit = child.value / child.visits
            explore = self.c * math.sqrt(math.log(max(1, parent.visits)) / child.visits)
            return exploit + explore

        def select(node: MCTSNode) -> MCTSNode:
            while node.children and not game.is_terminal_state(node.state):
                best_child = None
                best_score = -float('inf')
                for child in node.children:
                    score = uct_score(node, child)
                    if score >best_score:
                        best_score=score
                        best_child=child
                node=best_child
            return node

        def expand(node: MCTSNode) -> List[MCTSNode]:
            if game.is_terminal_state(node.state):
                return [node]

            children: List[MCTSNode] = []
            actions = game.get_available_actions(node.state)
            for a in actions:
                next_state = game.transition(node.state, a)
                child = MCTSNode(next_state, parent=node, children=[], action=a)
                node.children.append(child)
                children.append(child)
            return children

        def simulate(nodes: List[MCTSNode]) -> List[float]:
            results: List[float] = []
            for node in nodes:
                state = node.state
                while not game.is_terminal_state(state):
                    acts = game.get_available_actions(state)
                    if not acts:
                        break
                    a = random.choice(acts)
                    state = game.transition(state, a)
                results.append(game.get_result(state))  # >0 black win, <0 white win, 0 draw
            return results

        def backprop(children: List[MCTSNode], results: List[float]) -> None:
            for node, res in zip(children, results):
                curr = node
                while curr is not None:
                    curr.visits+= 1

                    if res != 0.0:
                        winner = 0 if res > 0 else 1  # 0 = black, 1 = white
                        curr_player = curr.state.player_to_move()
                        # parent player is 1 - curr_player
                        # good when winner != curr_player
                        if winner != curr_player:
                            curr.value+=1
                    curr = curr.parent

        while time.time() < deadline:
            leaf = select(root)
            children = expand(leaf)
            results = simulate(children)
            backprop(children, results)
        # if never expanded, just pick a random legal move bc why does this keep happening?!
        if not root.children:
            return random.choice(root_actions)

        best_child = max(root.children, key=lambda n: (n.visits, -n.action))
        return best_child.action

    def __str__(self):
        return "MCTS"
    

###################################################
#
# Part 3: Final Agent
#
###################################################




def get_final_agent_9x9():
    """Called to construct agent for final submission for 9x9 board"""
    return BetterMCTSAgent(c=1.25, max_rollout_depth=46)
    

def get_final_agent_5x5():
    """Called to construct agent for final submission for 5x5 board"""
    return MCTSAgent()


class BetterMCTSAgent(GameAgent):
    """A PUCT-style MCTS agent adapted from the original MCTSAgent.
    Uses heuristic seeding, PUCT-like selection with a heuristic prior, and
    value-based backpropagation to give denser signal than binary wins.
    """
    def __init__(self, c: float = 1.2, max_rollout_depth: int = 30):
        super().__init__()
        self.c = c
        self.max_rollout_depth = max_rollout_depth
        self.search_problem = GoProblem()

    def _intelligent_rollout_policy(self, actions, state):
        if len(actions) <= 2:
            return random.choice(actions)
        board = state.get_board()
        board_size = board.shape[1]
        player = state.player_to_move()
        opponent = 1 - player
        center = board_size // 2
        weights = []
        for action in actions:
            row, col = divmod(action, board_size)
            weight = 1.0
            dist_from_center = abs(row - center) + abs(col - center)
            weight *= 1.0 / (1.0 + dist_from_center * 0.15)
            adjacent_count = 0
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = row + dr, col + dc
                if 0 <= nr < board_size and 0 <= nc < board_size:
                    if board[player][nr][nc] == 1:
                        adjacent_count += 1
                    elif board[opponent][nr][nc] == 1:
                        adjacent_count += 2
            weight *= (1.0 + adjacent_count * 0.3)
            weights.append(weight)
        total = sum(weights)
        if total > 0:
            weights = [w/total for w in weights]
            return random.choices(actions, weights=weights)[0]
        return random.choice(actions)

    def _evaluate_position(self, state, game):
        if game.is_terminal_state(state):
            return game.get_result(state)
        board = state.get_board()
        black_stones = int(board[0].sum())
        white_stones = int(board[1].sum())
        diff = black_stones - white_stones
        return max(-1.0, min(1.0, diff / 10.0))

    def get_move(self, game_state, time_limit: float):
        game = self.search_problem
        game.set_start_state(game_state)
        root_state = game.get_start_state()
        root = MCTSNode(root_state, parent=None, children=[], action=None)

        actions = list(game.get_available_actions(root_state))
        if not actions:
            return 0

        start_time = time.time()
        raw_budget = max(0.1, time_limit * 0.5)
        deadline = start_time + 0.96 * raw_budget

        def puct_score(parent: MCTSNode, child: MCTSNode) -> float:
            if child.visits == 0:
                return float('inf')
            exploit = child.value / child.visits
            prior = (self._evaluate_position(child.state, game) + 1.0) / 2.0
            prior = max(1e-6, prior)
            explore = self.c * prior * math.sqrt(max(1, parent.visits)) / (1 + child.visits)
            return exploit + explore

        def select(node: MCTSNode) -> MCTSNode:
            while node.children and not game.is_terminal_state(node.state):
                node = max(node.children, key=lambda c: puct_score(node, c))
            return node

        def expand(node: MCTSNode) -> List[MCTSNode]:
            if game.is_terminal_state(node.state):
                return [node]
            children: List[MCTSNode] = []
            acts = list(game.get_available_actions(node.state))
            scored = []
            for a in acts:
                ns = game.transition(node.state, a)
                scored.append((self._evaluate_position(ns, game), a))
            scored.sort(key=lambda x: x[0], reverse=(node.state.player_to_move() == 0))
            for _, a in scored:
                ns = game.transition(node.state, a)
                child = MCTSNode(ns, parent=node, children=[], action=a)
                child.visits = 1
                child.value = float(self._evaluate_position(ns, game))
                node.children.append(child)
                children.append(child)
            return children

        def simulate(nodes: List[MCTSNode]) -> List[float]:
            results: List[float] = []
            for node in nodes:
                if time.time() >= deadline:
                    break
                s = node.state
                depth = 0
                while not game.is_terminal_state(s) and depth < self.max_rollout_depth:
                    if time.time() >= deadline:
                        break
                    acts = game.get_available_actions(s)
                    if not acts:
                        break
                    a = self._intelligent_rollout_policy(acts, s)
                    s = game.transition(s, a)
                    depth += 1
                results.append(float(self._evaluate_position(s, game)))
            return results

        def backprop(children: List[MCTSNode], results: List[float]) -> None:
            for node, res in zip(children, results):
                curr = node
                while curr is not None:
                    curr.visits += 1
                    curr.value += float(res)
                    curr = curr.parent

        while time.time() < deadline:
            leaf = select(root)
            children = expand(leaf)
            results = simulate(children)
            if not results:
                break
            backprop(children, results)

        if not root.children:
            return random.choice(actions)
        best_child = max(root.children, key=lambda n: (n.visits, -n.action))
        return best_child.action

    def __str__(self):
        return f"BetterMCTS(c={self.c})"


