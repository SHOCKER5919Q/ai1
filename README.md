# ai

AI lab programs arranged set-wise. Each question folder holds `code.py` and its output (`output.txt`, or `output.png` for plots).

**`aiset.pdf`**: all 12 sets, question by question, with code and output.

| Set | Q1 | Q2 |
|---|---|---|
| [set1](set1/) | Missionaries & Cannibals BFS → [q1_missionaries](set1/q1_missionaries/) | BFS path → [q2_bfs](set1/q2_bfs/) |
| [set2](set2/) | Alpha-Beta pruning → [q1_alphabeta](set2/q1_alphabeta/) | Perceptron AND → [q2_and](set2/q2_and/) |
| [set3](set3/) | Perceptron AND → [q1_and](set3/q1_and/) | 8-Queens → [q2_nqueens](set3/q2_nqueens/) |
| [set4](set4/) | Decision Tree, salaries → [q1_dtree](set4/q1_dtree/) | 8-puzzle optimal moves (A*) → [q2_astar](set4/q2_astar/) |
| [set5](set5/) | IDDFS depth + path → [q1_iddfs](set5/q1_iddfs/) | MLFFNN → [q2_mlffnn](set5/q2_mlffnn/) |
| [set6](set6/) | Water Jug 4L/3L → 2L → [q1_waterjug](set6/q1_waterjug/) | KNN on Iris → [q2_knn](set6/q2_knn/) |
| [set7](set7/) | GA 8-Queens → [q1_ga8queens](set7/q1_ga8queens/) | k-Means on Iris → [q2_kmeans](set7/q2_kmeans/) |
| [set8](set8/) | Locally Weighted Regression → [q1_lwr](set8/q1_lwr/) | Perceptron OR → [q2_or](set8/q2_or/) |
| [set9](set9/) | Generative AI chat → [q1_genai](set9/q1_genai/) | Perceptron OR → [q2_or](set9/q2_or/) |
| [set10](set10/) | Tic-Tac-Toe minimax → [q1_tictactoe](set10/q1_tictactoe/) | Backpropagation → [q2_backprop](set10/q2_backprop/) |
| [set11](set11/) | DFS path → [q1_dfs](set11/q1_dfs/) | CNN cat vs dog → [q2_cnn](set11/q2_cnn/) |
| [set12](set12/) | Find-S → [q1_finds](set12/q1_finds/) | BFS 8-puzzle → [q2_bfs](set12/q2_bfs/) |

[others](others/): programs from the original notebook (`AI.pdf`) that no set asks for: `8puzzle` (BFS/DFS/IDDFS together), `em` (EM, two coins), `ga` (genetic algorithm, max ones).

Notes
- `set6/q2_knn` reads `/content/Iris.csv` (Colab path). `set4/q1_dtree` and `set12/q1_finds` read `salaries.csv` / `enjoysport.csv` from their own folder (included).
- `set9/q1_genai` and `set11/q2_cnn` download their models on first run (internet needed).
- `others/8puzzle/output.txt` is as saved in the notebook (only the end; BFS missing).
