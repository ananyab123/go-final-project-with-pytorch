from typing import Optional, Any, Union
import numpy as np
import torch
from go_search_problem import GoState, HeuristicGoProblem


BLACK = 0
WHITE = 1

def get_features(game_state: GoState):
    """
    Map a game state to a list of features.

    Some useful functions from game_state include:
        game_state.size: size of the board
        get_pieces_coordinates(player_index): get coordinates of all pieces of a player (0 or 1)
        get_pieces_array(player_index): get a 2D array of pieces of a player (0 or 1)
        
        get_board(): get a 2D array of the board with 4 channels (player 0, player 1, empty, and player to move). 4 channels means the array will be of size 4 x n x n
    
        Descriptions of these methods can be found in the GoState

    Input:
        game_state: GoState to encode into a fixed size list of features
    Output:
        features: list of features
    """
    #board_size = game_state.size
    
    # TODO: Encode game_state into a list of features

    if isinstance(game_state, dict):
        # from dataset 
        board = game_state["board"]      
        size = game_state["size"]
        player = game_state["player_to_move"]
    else:
        board = game_state.get_board()  
        size = game_state.size
        player = game_state.player_to_move()

    black = board[0]   # black stone
    white = board[1]   # white stone
    empty = board[2]   # empty intersection

    board_area = float(size * size)

    occ_features = np.concatenate([
        black.reshape(-1),   
        white.reshape(-1), 
        empty.reshape(-1),   
    ])                       

    turn_features = np.array([
        1.0 if player == 0 else 0.0,  
        1.0 if player == 1 else 0.0,   
    ], dtype=np.float32)

    
    num_black = float(black.sum())
    num_white = float(white.sum())
    material_features = np.array([
        num_black /board_area,                
        num_white / board_area,               
        (num_black -num_white) / board_area,  
    ], dtype=np.float32)


    def approx_liberties(color_plane):
        lib = 0.0
        for i in range(size):
            for j in range(size):
                if color_plane[i, j] == 1:
                    for di, dj in [(-1,0), (1,0), (0,-1), (0,1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < size and 0 <= nj < size and empty[ni, nj] == 1:
                            lib += 1.0
        return lib

    black_lib = approx_liberties(black)
    white_lib = approx_liberties(white)
    max_lib = board_area * 4.0  # eac intersection can have up to 4 liberties

    liberty_features = np.array([
        black_lib / max_lib,
        white_lib / max_lib,
        (black_lib - white_lib) / max_lib,
    ], dtype=np.float32)

    edge_mask = np.zeros_like(black)
    edge_mask[0, :] = 1
    edge_mask[-1, :]= 1
    edge_mask[:, 0]= 1
    edge_mask[:, -1] = 1
    black_edges = float((black* edge_mask).sum())
    white_edges = float((white * edge_mask).sum())

    edge_features = np.array([
        black_edges/ board_area,
        white_edges/ board_area,
    ], dtype=np.float32)


    center_i = size // 2
    center_positions = []

    if size >= 5:
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                ci, cj = center_i + di, center_i + dj
                if 0 <= ci < size and 0 <= cj < size:
                    center_positions.append((ci, cj))
    else:
        center_positions.append((center_i, center_i))

    black_center = 0.0
    white_center = 0.0
    for (ci, cj) in center_positions:
        if black[ci, cj] == 1:
            black_center += 1.0
        elif white[ci, cj] == 1:
            white_center += 1.0

    center_features = np.array([
        black_center/len(center_positions),
        white_center/len(center_positions),
    ], dtype=np.float32)

    def stones_in_atari(color_plane):
        count = 0.0
        for i in range(size):
            for j in range(size):
                if color_plane[i, j] == 1:
                    libs = 0
                    for di, dj in [(-1,0), (1,0), (0,-1), (0,1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < size and 0 <= nj < size and empty[ni, nj] == 1:
                            libs += 1
                    if libs == 1:
                        count += 1.0
        return count

    black_in_atari = stones_in_atari(black)
    white_in_atari = stones_in_atari(white)

    capture_features = np.array([
        black_in_atari / board_area,   # black stones almost dead
        white_in_atari / board_area,   # white stones almost dead
    ], dtype=np.float32)

   #combine features
    features = np.concatenate([
        occ_features,
        turn_features,
        material_features,
        liberty_features,
        edge_features,
        center_features,
        capture_features,
    ])

    return features.tolist()


class GoProblemSimpleHeuristic(HeuristicGoProblem):
    def __init__(self, size: int = 9, state=None, player_to_move: int = 0):
        super().__init__(size=size, state=state, player_to_move=player_to_move)

    def heuristic(self, state, player_index):
        """
        Very simple heuristic that just compares the number of pieces for each player
        
        Having more pieces than the opponent means that some were captured, capturing is generally good.
        Returns value from BLACK's perspective: positive = good for BLACK, negative = good for WHITE.
        """
        black_stones = len(state.get_pieces_coordinates(BLACK))
        white_stones = len(state.get_pieces_coordinates(WHITE))

        return black_stones - white_stones

    def __str__(self) -> str:
        return "Simple Heuristic"


class GoProblemLearnedHeuristic(HeuristicGoProblem):
    def __init__(self, model=None, size: int = 9, state=None, player_to_move: int = 0):
        super().__init__(size=size, state=state, player_to_move=player_to_move)
        self.model = model

    def encoding(self, state):
        """
        Get encoding of state (convert state to features)
        Note, this may call get_features() from Task 1. 

        Input:
            state: GoState to encode into a fixed size list of features
        Output:
            features: list of features
        """
        # TODO: get encoding of state (convert state to features)
        features = get_features(state)
        x = torch.tensor(features, dtype=torch.float32)
        return x.unsqueeze(0)

    def heuristic(self, state, player_index):
        """
        Return heuristic (value) of current state

        Input:
            state: GoState to encode into a fixed size list of features
            player_index: index of player to evaluate heuristic for
        Output:
            value: heuristic (value) of current state
        """
        # TODO: Compute heuristic (value) of current state
        
        features = self.encoding(state)
        with torch.no_grad():
          out = self.model(torch.tensor(features).unsqueeze(0).float())
          value = out.item()


        # Note, your agent may perform better if you force it not to pass
        # (i.e., don't select action #25 on a 5x5 board unless necessary)
        return value
    
    def __str__(self) -> str:
        return "Learned Heuristic"
