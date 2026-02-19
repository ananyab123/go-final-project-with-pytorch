[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/zZXfiJny)
# README

Tell us about your implementation!
Answer the conceptual questions!
1. What are the results? Do the scores surprise you at all? Report your findings in your README.
Tournament Results
Games played: 100
GreedyAgent + Simple Heuristic wins: 47 (47.0%)
RandomAgent wins: 53 (53.0%)
GreedyAgent + Simple Heuristic wins as BLACK: 20
RandomAgent wins as BLACK: 23
GreedyAgent + Simple Heuristic avg move time: 0.000s
RandomAgent avg move time: 0.000s
GreedyAgent + Simple Heuristic min time remaining: 27.0s
RandomAgent min time remaining: 27.0s

The scores are somehwat little surprising, because I would expect a reasonable heuristic to consistently beat a purely random player, but there was similar skill matching here despite the different implementations. However, the GreedyAgent is using a very simple heuristic, explaining why it does worse given that it's more likely to walk into captures or bad endgames. Thus, it makes sense why Random agent can do similarly well/better. The time wasn't too surprising though.

2. What is GreedyAgent’s strategy? Why, across multiple games, is it always more or less the same?
What is the problem? 

GreedyAgent's strategy is moving through the empty space mainly closeby (left to right, top down)after starting in the top left, but it only really looks seems to be starting in the top left corner of the grid and traversing left to right and top to bottom for the next empty space. It's always relatively the same. The issue is that sometimes the agent lands itself in situations where there is simply no way for it to win, so it's not actually anticipating or taking into account the other player's strategy. Thus, it's more concerned with surviving, and even so it's not doing the best job possible because it's not actually responding to the opponent.

3. The Greedy Agent currently has a deterministic strategy. Try shuffling the order of the actions before
evaluating them. Does this alter its performance against RandomAgent? Why are the results so different? 
Yes, it alters the performance against RandomAgent, and the results are diffent because the GreedyAgent’s heuristic mainly assigns the same score to multiple moves (because of the stone counting). Thus, without shuffling, the agent actually evaluates actions in a fixed order. Then it picks the first max-scoring move it sees, so it basically consistently follows the same line of play whenever there are ties. But shuffling affects which move is chosen among the ties which changes game to game, allowing the agent to get out of the worst deterministic habits, allowing GreedyAgent to win more.


4. Experiment with both of your agents to discover a search depth that obeys Go’s time constraints.
What is this search depth for each agent? Include your answers in your README.

I experimented with different search depths, and for MinimaxAgent, depth 1 was too shallow (only 36% wins), while depths 2 and 3 both performed well (76% and 72% wins respectively) and stayed safely within the time limit. Then, at depth 3, the average move time was about 0.047 seconds and the minimum remaining time across 50 games was still 26 seconds. Depth 4 became much slower and was not practical, so I chose depth 3 as the maximum safe depth for Minimax. For AlphaBetaAgent Depth 1 again performed poorly (26% wins), but depths 2-4 all did well (62–68% wins), and at depth 4, the average move time was still only 0.015 seconds and the minimum remaining time was 19.9 seconds over 50 games, so it comfortably satisfies the time constraints, so I chose depth 4 for AlphaBeta.

5. Use game_runner.py to compare the performance of your MCTSAgent and your adversarial search
agents. Summarize your results in 1–2 sentences in your README.

I ran 10-game tournaments between my MCTS agent and each of Greedy, IDS, and Alphabeta. In all cases MCTS won 100% of the games (10/10 vs Greedy, 10/10 vs IDS, and 10/10 vs Alphabeta), regardless of whether it moved first or second, showing it is significantly stronger than my adversarial search agents.


6. Although MCTS may be (somewhat) straightforward to implement, the behavior of MCTS agents
can be difficult to decipher. Your final task in this part of the project is to create a figure (i.e.,
using matplotlib, not a hand drawn thing) that help explain how your MCTS agent makes decisions.
Explain your findings in a short paragraph in your README. 

To better understand how my MCTS agent selects actions, I chose to generate a heatmap of visit counts and a heatmap of estimated win-rates for a mid-game 5×5 Go position. The MCTS repeatedly explores actions that seem pretty promising, while still giving some probability to unexplored moves. The visit-count heatmap basically shows that the center actions are explored far more than edge or corner locations. Thus, it's clear that the UCT tree policy explained in the handout actually strongly prefers moves that led to higher wins. And the win-rate heatmap shows a similar pattern, because the moves with high estimated win probability also received the most simulations, which shows that my MCTS agent is effectively balancing exploration and exploitation. Therefore, the actions with many visits are those with both high win-rate and also low uncertainty, which matches the theoretical behavior of UCT. However, corner and pass actions received basically no rollouts because early random rollouts judged them as weak. Overall, the figure shows that the MCTS agent focuses computational effort on strategically relevant areas of the board, explainin its strong performance against Greedy, IDS, and Alphabeta agents.


Hours taken: 20

Collaborators: NA

Known Bugs: NA

AI Use Description: NA
