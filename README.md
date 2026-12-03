# ai

AI lab programs with their outputs. Each folder holds `code.py` and its output (`output.txt`, or `output.png` for plots).

- **`aiset.pdf`**: all 12 sets, question by question, with code and output.
- Programs copied as-is from the Colab notebook export (`AI.pdf`) are marked *original*.

## Set-wise questions

| Set | Q1 | Q2 |
|---|---|---|
| 1 | Missionaries & Cannibals BFS → [missionaries](missionaries/) | BFS path → [bfs](bfs/) |
| 2 | Alpha-Beta pruning → [alphabeta](alphabeta/) | Perceptron AND → [and](and/) |
| 3 | Perceptron AND → [and](and/) | 8-Queens → [nqueens](nqueens/) |
| 4 | Decision Tree, salaries → [dtree](dtree/) | 8-puzzle optimal moves → [astar](astar/) |
| 5 | IDDFS depth + path → [iddfs](iddfs/) | MLFFNN → [mlffnn](mlffnn/) |
| 6 | Water Jug 4L/3L → 2L → [waterjug](waterjug/) | KNN on Iris → [knn](knn/) |
| 7 | GA 8-Queens → [ga8queens](ga8queens/) | k-Means on Iris → [kmeans](kmeans/) |
| 8 | Locally Weighted Regression → [lwr](lwr/) | Perceptron OR → [or](or/) |
| 9 | Generative AI chat → [genai](genai/) | Perceptron OR → [or](or/) |
| 10 | Tic-Tac-Toe minimax → [tictactoe](tictactoe/) | Backpropagation → [backprop](backprop/) |
| 11 | DFS path → [dfs](dfs/) | CNN cat vs dog → [cnn](cnn/) |
| 12 | Find-S → [finds](finds/) | BFS 8-puzzle → [bfs](bfs/) |

## Folders

| Folder | Program | Source |
|---|---|---|
| [finds](finds/) | Find-S algorithm (`enjoysport.csv`) | updated |
| [knn](knn/) | KNN classifier (Iris) | original |
| [kmeans](kmeans/) | K-Means clustering (Iris) | original, dataset changed tips → iris |
| [em](em/) | EM algorithm (two coins) | original |
| [dtree](dtree/) | Decision tree (`salaries.csv`) | updated |
| [and](and/) | AND gate using ANN | original |
| [or](or/) | OR gate using ANN | original |
| [8puzzle](8puzzle/) | 8-puzzle BFS / DFS / IDDFS together | original (not used in sets) |
| [bfs](bfs/) | 8-puzzle BFS | new |
| [dfs](dfs/) | 8-puzzle DFS | new |
| [iddfs](iddfs/) | 8-puzzle IDDFS with depth | new |
| [lwr](lwr/) | Locally weighted regression | original |
| [ga](ga/) | Genetic algorithm (max ones) | original |
| [ga8queens](ga8queens/) | Genetic algorithm (8 queens) | original |
| [alphabeta](alphabeta/) | Alpha-beta pruning + best move | updated |
| [tictactoe](tictactoe/) | Tic-tac-toe minimax | updated |
| [waterjug](waterjug/) | Water jug (BFS, 2 L in the 4 L jug) | new |
| [missionaries](missionaries/) | Missionaries and cannibals (BFS) | updated |
| [astar](astar/) | 8-puzzle A* | original |
| [nqueens](nqueens/) | N-Queens (permutations) | original |
| [mlffnn](mlffnn/) | Multi-layer feed-forward network (sklearn MLP, Iris) | new |
| [genai](genai/) | Generative AI Q&A (Qwen2.5-0.5B-Instruct, no API key) | new |
| [backprop](backprop/) | Feed-forward error + backpropagation (numpy, XOR) | new |
| [cnn](cnn/) | CNN cat vs dog (pre-trained MobileNetV2) | new |

Notes
- knn reads `/content/Iris.csv` (Colab path). dtree and finds read `salaries.csv` / `enjoysport.csv` from their own folder (included).
- 8puzzle `output.txt` is as saved in the notebook (only the end; BFS missing).
