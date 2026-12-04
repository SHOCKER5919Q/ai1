# ai

AI lab programs arranged set-wise. Each question folder (`q1`, `q2`) holds `code.py` and its output (`output.txt`, or `output.png` for plots).

**`aiset.pdf`**: all 12 sets, question by question, with code and output.

| Set | Q1 | Q2 |
|---|---|---|
| [set1](set1/) | Missionaries & Cannibals BFS → [q1](set1/q1/) | BFS path → [q2](set1/q2/) |
| [set2](set2/) | Alpha-Beta pruning → [q1](set2/q1/) | Perceptron AND → [q2](set2/q2/) |
| [set3](set3/) | Perceptron AND → [q1](set3/q1/) | 8-Queens → [q2](set3/q2/) |
| [set4](set4/) | Decision Tree, salaries → [q1](set4/q1/) | 8-puzzle optimal moves (A*) → [q2](set4/q2/) |
| [set5](set5/) | IDDFS depth + path → [q1](set5/q1/) | MLFFNN → [q2](set5/q2/) |
| [set6](set6/) | Water Jug 4L/3L → 2L → [q1](set6/q1/) | KNN on Iris → [q2](set6/q2/) |
| [set7](set7/) | GA 8-Queens → [q1](set7/q1/) | k-Means on Iris → [q2](set7/q2/) |
| [set8](set8/) | Locally Weighted Regression → [q1](set8/q1/) | Perceptron OR → [q2](set8/q2/) |
| [set9](set9/) | Generative AI chat → [q1](set9/q1/) | Perceptron OR → [q2](set9/q2/) |
| [set10](set10/) | Tic-Tac-Toe minimax → [q1](set10/q1/) | Backpropagation → [q2](set10/q2/) |
| [set11](set11/) | DFS path → [q1](set11/q1/) | CNN cat vs dog → [q2](set11/q2/) |
| [set12](set12/) | Find-S → [q1](set12/q1/) | BFS 8-puzzle → [q2](set12/q2/) |

[others](others/): programs from the original notebook (`AI.pdf`) that no set asks for: `8puzzle` (BFS/DFS/IDDFS together), `em` (EM, two coins), `ga` (genetic algorithm, max ones).

Notes
- `set6/q2` reads `/content/Iris.csv` (Colab path). `set4/q1` and `set12/q1` read `salaries.csv` / `enjoysport.csv` from their own folder (included).
- `set9/q1` and `set11/q2` download their models on first run (internet needed).
- `others/8puzzle/output.txt` is as saved in the notebook (only the end; BFS missing).
