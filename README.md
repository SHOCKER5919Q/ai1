# ai

AI lab programs with their outputs, copied as-is from the Colab notebook export (`AI.pdf`).
Each folder holds `code.py` and its output (`output.txt`, or `output.png` for plots).

| Folder | Program | Files |
|---|---|---|
| [finds](finds/) | Find-S algorithm | code.py, output.txt |
| [knn](knn/) | KNN classifier (Iris) | code.py, output.txt |
| [kmeans](kmeans/) | K-Means clustering (tips) | code.py, output.png |
| [em](em/) | EM algorithm (two coins) | code.py, output.txt |
| [dtree](dtree/) | Decision tree (Titanic) | code.py, output.txt, output.png |
| [and](and/) | AND gate using ANN | code.py, output.txt |
| [or](or/) | OR gate using ANN | code.py, output.txt |
| [8puzzle](8puzzle/) | 8-puzzle BFS / DFS / IDDFS | code.py, output.txt |
| [lwr](lwr/) | Locally weighted regression | code.py, output.png |
| [ga](ga/) | Genetic algorithm (max ones) | code.py, output.txt |
| [ga8queens](ga8queens/) | Genetic algorithm (8 queens) | code.py, output.txt |
| [alphabeta](alphabeta/) | Alpha-beta pruning | code.py, output.txt |
| [tictactoe](tictactoe/) | Tic-tac-toe minimax | code.py, output.txt |
| [waterjug](waterjug/) | Water jug (BFS) | code.py, output.txt |
| [missionaries](missionaries/) | Missionaries and cannibals (BFS) | code.py, output.txt |
| [astar](astar/) | 8-puzzle A* | code.py, output.txt |
| [nqueens](nqueens/) | N-Queens (permutations) | code.py, output.txt |

Notes
- knn reads `/content/Iris.csv` (Colab path); kmeans, dtree, lwr load seaborn datasets.
- 8puzzle output is partial in the notebook: only the end was saved (BFS section missing, DFS path shortened).
