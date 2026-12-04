#!/bin/bash
# Creates the AI lab folder (set1..set12 / q1, q2 + others) with every code and output, exactly as in the repo.
# Usage:  bash make_ai.sh            -> creates ./ai
#         bash make_ai.sh myfolder   -> creates ./myfolder
set -e
D="${1:-ai}"
mkdir -p "$D" && cd "$D"

mkdir -p others/8puzzle others/em others/ga set1/q1 set1/q2 set2/q1 set2/q2 set3/q1 set3/q2 set4/q1 set4/q2 set5/q1 set5/q2 set6/q1 set6/q2 set7/q1 set7/q2 set8/q1 set8/q2 set9/q1 set9/q2 set10/q1 set10/q2 set11/q1 set11/q2 set12/q1 set12/q2

cat > README.md <<'AI_EOF'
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
AI_EOF

cat > others/8puzzle/code.py <<'AI_EOF'
from collections import deque

start = (1,2,3,4,0,6,7,5,8)
goal  = (1,2,3,4,5,6,7,8,0)

def moves(s):
    i = s.index(0)
    r,c = divmod(i,3)
    for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)]:
        x,y = r+dr,c+dc
        if 0<=x<3 and 0<=y<3:
            j = x*3+y
            a = list(s)
            a[i],a[j] = a[j],a[i]
            yield tuple(a)

def bfs():
    q=deque([(start,[start])])
    seen={start}
    while q:
        s,p=q.popleft()
        if s==goal: return p
        for n in moves(s):
            if n not in seen:
                seen.add(n); q.append((n,p+[n]))

def dfs():
    q=[(start,[start])]
    while q:
        s,p=q.pop()
        if s==goal: return p
        for n in moves(s):
            if n not in p: q.append((n,p+[n]))

def iddfs():
    for depth in range(30):
        q=[(start,[start],0)]

        while q:
            s,p,d=q.pop()

            if s==goal:
                return p

            if d<depth:
                for n in moves(s):
                    if n not in p:
                        q.append((n,p+[n],d+1))

def show(p):
    for s in p:
        print(s[:3]); print(s[3:6]); print(s[6:]); print()

print("BFS"); show(bfs())
print("DFS"); show(dfs())
print("IDDFS"); show(iddfs())
AI_EOF

cat > others/8puzzle/output.txt <<'AI_EOF'
DFS
(2, 0, 5)
(3, 1, 6)
(4, 7, 8)

(0, 2, 5)
(3, 1, 6)
(4, 7, 8)

(3, 2, 5)
(0, 1, 6)
(4, 7, 8)

... (1240 more states omitted) ...

(1, 2, 0)
(4, 5, 3)
(7, 8, 6)

(1, 2, 3)
(4, 5, 0)
(7, 8, 6)

(1, 2, 3)
(4, 5, 6)
(7, 8, 0)

IDDFS
(1, 2, 3)
(4, 0, 6)
(7, 5, 8)

(1, 2, 3)
(4, 5, 6)
(7, 0, 8)

(1, 2, 3)
(4, 5, 6)
(7, 8, 0)
AI_EOF

cat > others/em/code.py <<'AI_EOF'
import numpy as np
data = [5, 9, 8, 4, 7]
pA, pB = 0.6, 0.4
for _ in range(10):
    r = []
    for h in data:
        probA = pA**h * (1-pA)**(10-h)
        probB = pB**h * (1-pB)**(10-h)
        r.append(probA / (probA + probB))
    pA = sum(r[i] * data[i] for i in range(len(data))) / sum(r) / 10
    pB = sum((1-r[i]) * data[i] for i in range(len(data))) / sum(1-np.array(r)) / 10
print("Probability of Head for Coin A:", round(pA, 3))
print("Probability of Head for Coin B:", round(pB, 3))
AI_EOF

cat > others/em/output.txt <<'AI_EOF'
Probability of Head for Coin A: 0.797
Probability of Head for Coin B: 0.52
AI_EOF

cat > others/ga/code.py <<'AI_EOF'
import random
L, P = 8, 10
pop = [random.choices([0, 1], k=L) for _ in range(P)]

while max(map(sum, pop)) < L:
    pop = sorted(pop, key=sum, reverse=True)[:P//2]
    for _ in range(P - len(pop)):
        a, b = random.sample(pop, 2); p = random.randint(1, L-1)
        c = a[:p] + b[p:]
        c[random.randrange(L)] ^= random.random() < .2
        pop.append(c)
    print(''.join(map(str, pop[0])), sum(pop[0]))

b = max(pop, key=sum)
print("Solution:", ''.join(map(str, b)), " Fitness =", sum(b))
AI_EOF

cat > others/ga/output.txt <<'AI_EOF'
11010110 5
11010110 5
10110111 6
10110111 6
10110111 6
11110111 7
11110111 7
11110111 7
11110111 7
11110111 7
Solution: 11111111  Fitness = 8
AI_EOF

cat > set1/q1/code.py <<'AI_EOF'
from collections import deque

ok = lambda m, c: 0 <= m <= 3 and 0 <= c <= 3 and (m == 0 or m >= c) and (m == 3 or m <= c)
q, seen = deque([[(3, 3, 1)]]), {(3, 3, 1)}
while q:
    p = q.popleft(); m, c, s = p[-1]
    if (m, c, s) == (0, 0, 0): break
    for dm, dc in [(1,0),(2,0),(0,1),(0,2),(1,1)]:
        t = (m-dm, c-dc, 0) if s else (m+dm, c+dc, 1)
        if ok(t[0], t[1]) and t not in seen:
            seen.add(t); q.append(p + [t])
print(*p, sep="\n")
print("Solved in", len(p)-1, "trips")
AI_EOF

cat > set1/q1/output.txt <<'AI_EOF'
(3, 3, 1)
(3, 1, 0)
(3, 2, 1)
(3, 0, 0)
(3, 1, 1)
(1, 1, 0)
(2, 2, 1)
(0, 2, 0)
(0, 3, 1)
(0, 1, 0)
(1, 1, 1)
(0, 0, 0)
Solved in 11 trips
AI_EOF

cat > set1/q2/code.py <<'AI_EOF'
from collections import deque
import numpy as np

S = tuple(map(int, (input("Start (9 nums, 0=blank): ") or "1 2 3 4 0 6 7 5 8").split()))
G = tuple(map(int, (input("Goal  (9 nums, 0=blank): ") or "1 2 3 4 5 6 7 8 0").split()))

def nbrs(s):
    i = s.index(0)
    for j in (i+3, i-3, i+1, i-1):
        if 0 <= j < 9 and (abs(i-j) == 3 or i//3 == j//3):
            l = list(s); l[i], l[j] = l[j], l[i]; yield tuple(l)

q, seen = deque([[S]]), {S}
while q:
    p = q.popleft()
    if p[-1] == G: break
    for x in nbrs(p[-1]):
        if x not in seen: seen.add(x); q.append(p + [x])

print(f"\nBFS: goal found in {len(p)-1} moves\n")
for s in p: print(np.array(s).reshape(3, 3), "\n")
AI_EOF

cat > set1/q2/output.txt <<'AI_EOF'
Start (9 nums, 0=blank): 1 2 3 4 0 6 7 5 8
Goal  (9 nums, 0=blank): 1 2 3 4 5 6 7 8 0

BFS: goal found in 2 moves

[[1 2 3]
 [4 0 6]
 [7 5 8]] 

[[1 2 3]
 [4 5 6]
 [7 0 8]] 

[[1 2 3]
 [4 5 6]
 [7 8 0]] 

AI_EOF

cat > set2/q1/code.py <<'AI_EOF'
from math import inf, log2

def ab(i, d, mx, a=-inf, b=inf):
    if d == 0: return V[i]
    for k in (0, 1):
        v = ab(2*i+k, d-1, not mx, a, b)
        a, b = (max(a, v), b) if mx else (a, min(b, v))
        if b <= a: break
    return a if mx else b

V = list(map(int, input("Leaves: ").split()))
D = int(log2(len(V)))
c = [ab(0, D-1, False), ab(1, D-1, False)]
print("Optimal value:", max(c), "| Best move: branch", c.index(max(c)) + 1)
AI_EOF

cat > set2/q1/output.txt <<'AI_EOF'
Leaves: 3 5 6 9 1 2 0 -1
Optimal value: 5 | Best move: branch 1
AI_EOF

cat > set2/q2/code.py <<'AI_EOF'
# AND Gate using ANN

def step_function(z):
    if z >= 0:
        return 1
    else:
        return 0


# Weights and bias
w1 = 1
w2 = 1
b = -1.5

# AND gate input combinations
inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

print("x1  x2  Output")

for x1, x2 in inputs:
    # Weighted sum
    z = x1 * w1 + x2 * w2 + b

    # Activation
    output = step_function(z)

    print(x1, " ", x2, " ", output)
AI_EOF

cat > set2/q2/output.txt <<'AI_EOF'
x1  x2  Output
0   0   0
0   1   0
1   0   0
1   1   1
AI_EOF

cat > set3/q1/code.py <<'AI_EOF'
# AND Gate using ANN

def step_function(z):
    if z >= 0:
        return 1
    else:
        return 0


# Weights and bias
w1 = 1
w2 = 1
b = -1.5

# AND gate input combinations
inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

print("x1  x2  Output")

for x1, x2 in inputs:
    # Weighted sum
    z = x1 * w1 + x2 * w2 + b

    # Activation
    output = step_function(z)

    print(x1, " ", x2, " ", output)
AI_EOF

cat > set3/q1/output.txt <<'AI_EOF'
x1  x2  Output
0   0   0
0   1   0
1   0   0
1   1   1
AI_EOF

cat > set3/q2/code.py <<'AI_EOF'
from itertools import permutations
N = int(input("Enter board size (N): "))
S = [list(p) for p in permutations(range(N))
     if len({r+c for r, c in enumerate(p)}) == len({r-c for r, c in enumerate(p)}) == N]
if S:
    print("Positions:", S[0], "\n")
    for r in S[0]: print(*('Q' if c == r else '.' for c in range(N)))
    print("\nTotal solutions:", len(S))
else: print("No solution")
AI_EOF

cat > set3/q2/output.txt <<'AI_EOF'
Enter board size (N): 8
Positions: [0, 4, 7, 5, 2, 6, 1, 3]

Q . . . . . . .
. . . . Q . . .
. . . . . . . Q
. . . . . Q . .
. . Q . . . . .
. . . . . . Q .
. Q . . . . . .
. . . Q . . . .

Total solutions: 92
AI_EOF

cat > set4/q1/code.py <<'AI_EOF'
import pandas as pd, matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

df = pd.read_csv("salaries.csv").apply(lambda c: c.astype('category').cat.codes)
X, y = df.iloc[:, :3], df.iloc[:, 3]
m = DecisionTreeClassifier(max_depth=3).fit(X, y)
print("Accuracy:", m.score(X, y))
plot_tree(m, feature_names=X.columns, class_names=['<=100k', '>100k'], filled=True); plt.show()
AI_EOF

base64 -d > set4/q1/output.png <<'AI_EOF'
iVBORw0KGgoAAAANSUhEUgAAAgQAAAGFCAYAAACCBut2AAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90
bGliIHZlcnNpb24zLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvgI3uAAAAAAlwSFlzAAAP
YQAAD2EBqD+naQAA5rJJREFUeJzs3XdUFFcbwOHfsrv03hEEQUQRsffea+y9t1gTE7tfNDFFo8YS
EzXFaIw19l5i7713bKAiiPTOUrZ8f6ArC4uColjuc47nMHPvzLyL7Mw7d+7cK9FoNBoEQRAEQfio
GRR2AIIgCIIgFD6REAiCIAiCIBICQRAEQRBEQiAIgiAIAiIhEARBEAQBkRAIgiAIgoBICARBEARB
QCQEgiAIgiAgEgJBEARBEBAJgSAIgiAIiIRAEARBEAREQiAIgiAIAiIhEARBEAQBkRAIgiAIgoBI
CARBEARBQCQEgiAIgiAAssIOQBDeR8HBwURFRRV2GEIu7O3tcXd3L+wwBOG9IhICQcin4OBgfH19
SUlJKexQhFyYmpoSEBAgkgJByAeREAhCPkVFRZGSksKoWX/j5lWysMMRsgkJus3ccQOJiooSCYEg
5INICAThFbl5laS4X4XCDkMQBKFAiE6FgiAIgiCIhEAQBEEQBPHIQBCEd8CdK+d4cPs6nr5lKeFf
Kdd6x3dtID7m+dsdvpVq4OVb7m2EKAgfPNFCIAhCodq2bAHTPuvCjXPH+HFYJ/5bvSjXuhv+mk3A
xVOEBt0hNOgOiXExbzFSQfiwiRYCQShAd69d4MHt66SnKihfqxGuniXQaDRcO3OEqLAQivtVwMPH
T1t/58o/adCuB1dOHsJAKqVKg5YkxEZx4cgeHF098K9WN0fdyycOYmhkTIU6TZBKpQAc2LicVEUK
JmbmlKpQnSLFvHW2a9i+F5dPHEAikVClQUukMhnXzx7D1NwCr9LltXX3rvuHeq27YmRimufPfOfK
OYr7VUAqy//pJCM9jfV/zOTbRVvw9q/I3WsXmDa8M0069UMml+vdpsOg0aJVQBDeAJEQCEIB+fO7
L7lwdA9lazTAyMgEn3JVAJg1qg+P7gXg7VeBZbMm0f2Lb2je7VMAFk0dw/FdG3DxKE7AxVOc3LOZ
0KA7uJcozb+//kC3EV/TpFNfbd0Tuzfh5OpBUMAV9m9czv/m/wvA44eBKJISSVUks+qX7/ls6m9U
rNNUu93p/duwd3bjwe1rnNq3lVEz/yYtNYW1v01jyrL/AAi4eIp96/+haZf+L/2skWEhHN66miPb
VmNmYcXUFbuRIuPojnW53rU36zowx0X+8YN7SGVSvP0rAlDCvxIajYbwkAe4epbQu5/Lx/fz8M4N
fMpWybWOIAj5JxICQSgAQTcvc+bAdn777zKm5pba9Xeunuf25TP8secqhkbG3Lt+icn9W9Gs60Ak
EgkAg76Zg5dvOe5du8iE7g1YfOg2Ng7OnN6/nb1r/9YmBADdR3yNf7W6ZKSnM7x5OQJvXKK4XwU6
Dx3P5RMHiI0KRyqTc2jzKm1CANBv3I8U96tAcmI8A+tlXkQr1mnK4h/H8fjBPYoU82b3msW06j0s
18+YmpLMqX1bObRlFVGPQ6jzSRcm/bEeF4/i2jrhIQ+JjQjTu71Go8mxLiEmCksbO511FtZ2xMdE
6r3Y12nZiaiwUO4HXGXRlDH0HvMDLboPyjVmQRDyTiQEglAAQoLu4F2mkk4yABD2MJDifhUwNDIG
wLtMBVTKDOJjIrG2cwTAs1RZAKwdnLCydcDGwRkAG3snkhLidPZXsnxVAOSGhhT3q0BYcBBObsUY
1b4mRYuXxKGIO/ExkaQpknW2e/ZYwMzCCoD0tFQMjYxp1nUge9f/Q8dBY7h5/iSfT/0j1884sVcT
op+E8tnU36nasJXeOk5uHpiaW+gte5YAZWVmZU1yYoLOupSkBMwtrfXuo+Pgsdqfb5w7zk9f9BQJ
gSAUEJEQCEIBsHdx41HgLVRKpc6zdFtHFx7fv4tGo0EikRAe8hC1SoWF9fO74qwXSn0XzaxC79/B
s1RZNBoNjx/cwdbRhVuXzuDqWYLJi7YAsGPFH5w9uENnu9z227hjH0a1r4mltS0N2/VEbmiY67HH
zF7KwS2r+HvaePauXUL9tt2p0rAVRsYm2jr5bSFwcS9OckIcTx7dx7moJ08e3UeRlIiTW7EX/h4A
zK1sUGaka3+3giC8HpEQCEIB8K1YAyc3Dyb3a0WVBi2QGxlTvlYj/KrUxsTcgh+Hdca3YnUOb1tD
676faTsD5tdfU8ZQqW5T7l67gJGxKb4Va/AkOIg7V8+zet5U0tNTOb5rIy4eXnnan7mVDeVqNmD9
n7P47b9LL6zr6uVD79Hf03Pkt1w7fTgzOZg+gYp1mjDs+/nI5HI6Dx2Xr89jYmZOk879mDa8C7Vb
duL4rvW06D5I26nx6I51lCxfFSe3YiQlxHFk2xoAEuNiOLBpBc26DRTJgCAUEJEQCEIBkEgkTP5r
C0e2r+HB7eso09PxKVcFAwMDpi77jwObVxIV9ogeX3xDjaZttdu17DFE+7OxqRkNO/TWLlvbO1Gz
WXud43w54y+O7liHb4XqNO06AIlEgotHcb7+cwPnD/+Hg0tRJsz7l9uXz+g9BkDTLgOQSp9/9ctW
r096qgJbR5c8fVYDAwPK1WxIuZoNUSQncXLPZr13/3nVb/x0Dm/9l4e3r9N+4CjqtemuLQsPeYh7
CV8AlOlphAbdAYkEM0srhv8wnwq1G7/ycQVB0CXRvM43WRA+QhcvXqRSpUrM2Xj8rc5l0K6UGVtu
Jb+8Yh4pkhLZs24Je9b+zZg5y/Au82HMyxB44xJjOtbmwoULVKxYsbDDEYT3hhiYSBDeE9nv9F+X
UplBVNgj+o6d+sEkA4IgvDrxyEAQ3hODJ/9coPuzsLbl00mzC3SfgiC8v0QLgSAIgiAIooVAEN5V
BzevRJGcRKteQwukXn6c3r+d//79C4BWvYZRtWHLF9ZXZmQw88ue2Dm7MmTyXO36yLAQ1v0+g+A7
N1AqMxj09RxKVaiGSqlk+7IFXDy+D0NDY9oO+FJnmGZBEN4+kRAIwjuqQu3GqNXqAquXV/dvXWXe
V0MY/M0cJBIJv/5vEDNWH6Bo8VK5brP+z5mkpaYQev+Odl1qSjJf9WhE1Yaf0GfsFIyMTSnimTnH
wqbFP3Nq7xZ6j/6BhNgoZo/uw+wNx3FwcSuwzyEIQv6IhEAQCpFKpWLTop+5evoQxUqWwdHVAxMz
cxp37Mul4/u1d/571i4hIy2VyLBHBN64jH+1unQZ/j8kEolOvYKwf8NymnTqS/2nr/8F3rjM/g3L
6D9hut76QQFXCLx+kcYd+7Jvw1Lt+r3rluDiUZzB38zJsc3FY/voOHis9rXBG+dOcGDjcrp9PrFA
PoMgCPknEgJBKERbl/zCmf3b6DXqO8JDHrJ05kTafzoKgNjIJyQnxgMQExHGf//+Rd9xU6lYtymL
po7Fw8eP6k3a6NTL7urpwyyb9bXesvptu9O6z2c51ocFB1KnZSftcrGSZTi9f7vefWSkp7No6lhG
z/6HWxdP6ZQF3riET9kqzB03gJiIMMrWaEj7gSORyeXYOrpw99oFajXvQEZ6OvcDruQYblkQhLdL
JASCUIhO7tlC///NwK9yLQCdAYWyq/tJZxo9HbioXuuu3A+4SvUmbV64fy/fcgz7bp7eMmsHJ73r
01NTkT+dewHA0MiYNEWK3rprf5tGw/a9cHBx41a2spSkRA5uXkm/8dOwtLFj2eyvUSkz6Pb5RLqP
mMSUwR04tXcrKmUGnqXKkpGe/sLPIgjCmyUSAkEoRIrkJCytbbXL2Wf+y8rM0kb7s1xuiCI58aX7
Dwq4ku8WAhsHJ6KfhGqXo8Mf5zqK4Y4Vv+Pq6cPu1YtISogjISaKH4d1ZtIf67F1dKFqw1bUa90V
yJy0aMeKP+j2+UTcvEry++4rPAkOwsLGjuVzvnnhZxcE4c0TCYEgFCKv0uU4tmsDPb74BkVSIucP
76bu0wtogez/FVoIKtZpwvblv9Gix2AAjmxfQ4dBY/TW/XHFHjTqzMFOL504wNmDO+g58lsAKtVr
zvo/fyIjPQ25oRG3Lp3W6TQolclw9fIh8MYlTvy3iVnrj7zy5xQE4fWJhEAQClH3EV/z3cA2HN2x
DrVKhVPRYtqpkguCuZUN3v42L6+YRe2WnTm6Yx2DGpREowGfclWo0SRz/oWrpw+zf8MyRs/+B0Bn
6Oaw4EBMzMwpVrIMAJXrN+fYjrV8Wt8HYzML5HJDvl64EYCbF07y97TxpKUqiH4SSt9xU3HzKlkQ
H1kQhFck5jIQhHwq6LkMVEolTx7dx8rWnu8GtqHHl99QsU5TYiOfoFarsXMqQkx45pTCtk6ZTfdx
UeGoVCrsnIro1CtIYcFBALi4P585MSk+ltjIJxT19s1RPyk+lviYKFw9S+isjwwLISMtFaeintpZ
HpMT4wl7EIhULsO5qBcmZuYFFreYy0AQXo1oIRCEQhQWHMTsUX3QaNQ8efSAyvWaUaF2EwBsHJy1
9Z4lAs9Y2z9v7s9aryBlTQSeMbeywdxKf4tDbmX6xhYws7DC219crAXhXSISAkEoRHZORRj23Twk
BhLsnF2xtnMs7JAEQfhIiYRAEAqRoZGxuFMWBOGdICY3EoSPROj9u4guQ4Ig5EYkBILwkRjZthoZ
6WmFGkNEaDAhQbcJCbpNelqq3jrxMZGEBt0hIjT4LUcnCB838chAEIS35p+fviL47k3CQ+7z44q9
lCxfVVuWOclRX25fPou9sxuevmUZ+/OyQoxWED4uIiEQhLcsJjyMlOQEpDK5tid/2MNAVColJmYW
2Dq6IJFItPVDgm7j5lWSpIQ4AMwtrQGIehKKhbUtRsYmOevGxyKTG2JsapZrHGq1mujwx1jbOSA3
NHppjAVhwrxVAAxt6p+j7O9p47GysWflmVDkhoYFdkxBEPJGJASC8JYkJ8bzTd+WxEaGYWpuha2T
C1OW7gJg3sShJMREkapIxtDImG8WbqJIscypgj9vWZF6rbty4/wJEuNiGPT1bI7t3EBI0G0USYl8
89cmfCvW0NZt1KE3l08cIDE+ll4jv6VNvxE5Yjm2cz1LZkzA0MiE5MR4eo36jubdPn1hjNmFhzzI
9RGEq6ePTlLzMoqkRI7tXM+iQ7eJi47A0sZOJ9ERBOHNEwmBILwl188ew9bRhZ83nchRNn3VPlKS
EoiLiuDQ1n/Z/PcvfDZlgba8Yt2mjJq1hDMHdjDj8278sHQX/tXqsmvVQrYtXaBNCAA8S5VlxLQ/
CQsOYnznelRv0hZHV3dtedSTUP6dN4X/zV+DmaUV8TFRzPisG3VadX5hjNkt/nEcjx/c01v286YT
GJmY5vl38yTkPqYWVvw1ZTT3rl8kKT6WjoPH0mXYhDzvQxCE1yMSAkF4S7zLVGTR1DFM7t+KMlXr
Ur9Ndxxd3VEplfw8bgAXjuzB2t4RZUY6rp4+OtvWat4RAK/S5bG0tce/Wl3t8pHta3XqNurYB8gc
WMi3ck0Cb1zSSQjuXDlHXFQE874aol1naWtPXGR4rjHq8+mkWbm2EBjm8+5eJpOTFB9LreYd+GrB
GsKCgxjVrga1mnfIMfKhIAhvhkgIBOEtsXMqwu+7r3Dj7DGunD7MuM51+G33FQJvXCL80X1WnH6E
3NCQ4/9tZO+6JTrbyuRyACQSCTKZXLteIpGg0ah16iqSErVDAScnxGNkontxNjIxoUgxb+ZsPK43
Tn0xPuu3kFVBthDYuxRFJpdTtno9IDOZcXQtStSTEJEQCMJbIhICQXhLkhLiiIsKx8HVnXI1GrB/
wzIy0lIxMjYlPiaSO1fPkZGWypoF07B1fPXhiBdPG0f7T0dx58o5Qu/fxrdiTZ1yv8q1SYqPZenM
idRp1RkjE1MkEgNcPUvkGqM+k/5Yn+/YYiLCSElKQKXMIPJxMOaW1rh6+WBiZk6tFh1Z8fO3tOw5
hICLp4mNjKB46fKv8isQBOEViIRAEN6Sy8f3s3r+j0gMDLCxd2T49/OxcXDGxsGZpl0GsGT6BOxd
3Gjd5zPuXDmr3S7r4wOZTIaze3HtsqGxMY6uHjrHqftJF5bOnIShkRFf/7lJ21rg6lkCicQAY1Nj
pi7fzbo/ZvDbN5+TpkjByMSUnzedyDXGgrJt2QLOHdyFoZEJq+f/iFQmZd728wAM+noOy2d/w/xJ
w3As4s63i7fmOm+CIAgFT8x2KAj5VNCzHRakdqXM2HIrubDDKFRitkNBeDVipEJB+IBk74woCIKQ
VyIhEIQPyG//XSrsEARBeE+JhEAQBEEQBJEQCMK76PrZY1w8trewwxAE4SMi3jIQhHfQ7ctnSE6M
p2KdpoUax/kju7l5/gSuxUpoBzxSqVSc2ruFh3duoFJm0KhDnzyNFRASdJuDm1cC6OzvmciwEI7t
XAdA3U+6Yu/sCkDAxVOcO7QLK1sH2vb/oiA/niAIWYgWAkEQcnXt9BGC7wZg9HSSJI1Gw5TB7dn4
12wkEglmFlbaQZNeRiqTY2ZhRURoMMf/26hTFhv5hDEdavHo3i1CAm8ztlNtEmKjAJDLjVCrVOxd
90/BfjhBEHSIFgJBeEPSFClsXDSH7iO+1k70c+PccZIS4qjW6BPuXDnH6f3bMDCQ4uBSlDqfdMbU
3DLHfs4d+g8La1tKVagGwKXj+5EbGlGmah0gc5Khswd3kpGWSsW6zShWskyBfo6yNepTu0Xm0Mkn
92wmIuQhv24/m2OGxJdxcfei4+CxHN62miPb1uiU7V2/lHI16vPljL8AmDO6L/s3LKPDoDF4+1fE
zNKKc4f+K5gPJAiCXiIhEIQ3xMjElEvH9lGmah3KVq8PwL/zptJ+4EgAZIaGmFlYoVZruH3lLLv+
XcjPm04ilel+La+cOoiLe3FtQnDz/AmMTc0oU7UOty+fZcHXw6nSoAUSJEwd2pEvpi/UHi+rh3du
cGT7mhzrAUpXrkXles1f+pkunzhI7VadOLpjHTERTyhXoz4+5ark/ZeSi6Cbl3WOX7ZGAy6fPPja
+xUEIe/EIwNBeIMatO/Foc2rAAgPecjjB3epUKcJkDkroYdPGdRqFdb2jiTERhF6/06+9r/2t2l4
+PgBoEGDh48fh7eu1ltX9rTJXt8/I6O8TUYUGxHGsZ3ruXn+BMmJcfwwuD3Hd23IV8z6JMXFYmZh
pV02tbAkMS76tfcrCELeiRYCQXiD6rbqzOp5U1EkJ3Fw80rqtemGVCoFYOXc77hwdA+V6zV/+ize
iKSEuHzt/8mjB1So3Vh7MS1dqSZFiunv4KdUZpCcGK+3LC1NkafjWdjY4W1mzohpfwJQxMObfRuW
Urtlp3zFnXO/tiTGx2qXk+LjsLSxf619CoKQPyIhEIQ3yNzKBv/q9Ti5exOHt/7L138+v5u+fOIA
w7+fj0+5KiiSEtmyZJ7efZiZWxEfE6ldfnD7uvbxQRGP4ti7uNJ+4KiXxvKshUCfvLYQ+JSrwpWT
h7TLyox0pNLXP42U8K/EpeP7aNZ1AAAXj+2ldKWaL9lKEISCJBICQXjDGrbvyYJJw3Ao4k5Rb1/t
et+K1fntm8/wr1aX6+eOI5Pr/zpWqteM7z5tS0JsNFFhIYQ9DNQmBD1Hfct3A1pz+/I5XDy8kEgk
VKrXHL/KtXLsx9XLh46Dx77WZ2nQtgfbls5nxojuWNrYc3LPZsbMWQpAdPhj9m9cTtfh/9O7bUJs
NFuW/ELw3QAeP7jH8jnfUKFWY/yr16Nxp77sWPE70z/vBsC96xe1rRCCILwdIiEQhDesQu0mtO3/
BT7lquqs7/+/nzi1dwvJCfG06DGEe9cvamcuLFO1LhnpaUDmXfkP/+zkzpWzNGzfi4z0NGSyzFf9
PEuVZf7Oi1w6vo/o8Mdo1Op89/7PD2NTM2ZvOMbpvVtJT0+j/cCRuHhkzr54+/JZAm/kPnSygVSK
mYUVvhWr41uxOoA2VitbB37ZeobTe7cB8NmUBZhbWr+xzyEIQk5itkNByKd3ebbDgvbPT19x/9ZV
6n3SNcdAQtldPnEADx+/Ap0uGTIHJjq8dTXXzx7L01wNYrZDQXg1ooVAEIRcVa7XHEsbO+3ARC9S
vlajNxKDXG6Eo6u7GKVQEN4wkRAIgpAr/+r18K9er1Bj8PaviLe/uNMXhDdNjEMgCIIgCIJICASh
MO1c+Sfr/5xZ2GG8U7b8/Qtb/v6lsMMQhI+OSAgEoRClpiShSE4s7DBe2ZWTB+lX25N+tT2ZM6Zf
jvJd//7F560q8XmrSjkmJ8qtTJGSjCIl+U2HLghCNqIPgSAIr6x05VrM3XyKU3u3cu7QLp2ygIun
WLvgR8bOXYFEImHWyF54+ZbD27/iC8sEQSgcooVAEN4ClUrFpkVzGN2hFv3reDGha4McdQ5tWUW/
2p4MqOvNhK4NOHvw+QX29uWzTOrVjIH1StCvtqd2/oDc1heES8f38/vkEdy6eDrXOnJDI2wcnDG1
yDlL4+Gtq2naZQD+1epSpmodmnTuz8Etq15allVo0B0mdGvInSvnCuxzCYKgn2ghEIS3YOuSXzj+
30YGfzMXJzePHDMaAtRs3oHytRqhUWt4/PAev/5vMKUr18Tc0pq/p4+nebdPKVezIQYGBpg+HYI4
t/XZnTv0H799M1xvWYvug+n62Vc51peqUJ3Ix49Y8fO3xEaFU79td+q36Y6jq3uePnN4yANKV34+
/LBb8ZIc37XxpWXP3Lp4mt8mf86XMxbhXebDHu9BEN4FIiEQhLfgxO7N9B33o3bIYX3ioiJYNmsS
gTcvk6ZIJik+lrCHgZTwr4SdkytnD+5EIpFQvlYjjIwz5x7IbX125Ws1ZO7mU3rLjE30jzFgYmZO
0y79adqlPxGhwRzZvoYpQzpgbedAl+Ff4V+t7gs/s0qlxMBAql2WSmWolBkvLQO4euoQp/dt5es/
N+DkVuyFxxEEoWCIRwaC8BZkpKfleuF9ZvGPY3HxKM63i7Ywd/Mp3IqX0g5fPGrW31Su35yLR/cy
sm01ju1c/8L12V0+cZBR7Wvo/bdt2YKXxm/nVARP37IUK1mGkKA7xESE5WmbiNCH2uWI0IfYObu+
tAwyJ4VKS1WQGBvz0uMIglAwRAuBILwF5Wo2YNPinxn502JMzMz11omPiaR46fIUKebNlZMHeXQv
QFtmaGRM4459adyxL5sWzeHisX3UadU51/XZvUoLAcC9axc5vH01p/dtw7tMJRq278nInxbrfeSR
XbVGrVnx87c06dwf0HBg00oGfDXjpWUAXqXL0+PLb5j5ZS9GTPtTzHwoCG+BSAgE4S3oMeIbFnzz
GX1rFcPU3AIn12L8tPaQTp2Og8fy64RB/P7tCDx8yuBeorS27Ms2VYmPiUSZkYGFtS3j5i5/4frs
nnX+y4/T+7ezceEsGrTrydzNp7Cwts1RJzzkIRO61Sc9LY30VAX9anvSYdAY2vT9nGqNW3Ph6B4G
1isBQMP2vahUtxnAC8ue8SxVlom/r2P68K4M+e4XytXI2RFTEISCIyY3EoR8ep3JjZQZGSTFx2Ag
lWJpY09qSjIajUbbaqBSqVBmpGNkbEJiXAwmZhbI5HLiYyJRq1QYGptglqXjYG7rC4JKpUIqlb60
TkJMpM46EzMLjLPMfZCmSAHAyMQ0x/b6yhTJSU/3k/k7SU1JJj0tFUsbuzzFLSY3EoRXI1oIBOEt
ksnlWNs7aZeNs00aJJVKkUozOwZmvSO3snXQu7/c1heElyUDz+q8rOVBXyLworLsj1SMTc1y/J4E
QSh4olOhIAiCIAgiIRAEQRAEQSQEgiAIgiAgEgJBEARBEBAJgSAIgiAIiLcMBOGVhQTdLuwQBD0K
8v8lNjaW2NhYvLy8CmyfgvCuEgmB8N5SKpVcvnxZb5m1tTXe3t5v5Lj29vaYmpoyd9zAN7J/4fWZ
mppib2+fY31sbCyBgYE663x8fLC0zDlbI8CePXvYsmULa9aseSNxCsK7RCQEwnsrOTmZoUOHApCU
lMSDBw8oU6YMAHXq1GHu3Llv5Lju7u4EBAQQFRX1wtjGjBnDlStXmDlzJnXq1HkjsXwsjh49yoQJ
EyhXrhxz5szBzOzF4xLY29vj7p5zVsYDBw7Qv39/SpYsqV03f/58atSoUeAxC8L7RiQEwnvLysqK
8+fPA3D8+HH69eunXQ4ODiYyMhILCwsCAwPx8/MjKCgIGxsbbGxsAHj48CHm5ubY2WWOgKfRaAgO
DgYyL/oSiSTXY7u7u+u94ABER0fTokULbt++zb59+6hb98WzAgovV7FiRSpUqEDr1q0ZO3Ysu3bt
0v6/5Ve5cuU4fvy4djkhIYHz588jkUhwcXGhSJEiuW6bmJjI/fv3SU9Pp0iRIjp1IyMjtY8XZHmY
60EQ3jXir1b4IE2bNo2wsDAuX75MiRIl2L9/PxMnTqRTp0506tQJgClTplC7dm369evHgwcP6Nix
I8nJyaSlpeHs7MyePXtybUrOTWhoKE2bNiUyMpJDhw6JoXMLUL169Th8+DDNmjWjXr167N2794UX
79wkJSVpE0eZTIZCoWDEiBFoNBoeP35MzZo12bBhQ46EcOPGjQwePJiiRYsik8kYPHgwgwcPJjU1
le7du3PhwgXMzc1RKBRs375d21olCO8LkRAIH6ykpCTu3r2LoaHhS+t++eWXdO3alYYNGwKZCcWf
f/7J+PHj83y8e/fu0aRJE1QqFceOHdNplhYKRsWKFTl27BhNmjShVq1a7N+/n+LFi+drH4GBgdpH
TRYWFhw6dIhTp07x4MED4uLiGDRoEMePH8/xmGfFihUsXryY9u3b66yfO3cuFhYWbNq0CYDt27cz
efJk7bIgvC9EQiB8sNq0aZOnZAAyHzkEBwezbt067bqqVavm+VhXr16ladOmWFlZsW/fvlwfJwiv
r1SpUhw/fpwmTZpQu3Zt9uzZQ9myZfO8ffZHBufOnaNdu3YYGxtjbW1NSEgIjx49yrFdp06dGDx4
MEuXLqVZs2b0798fExMTjh8/zt27d7l586a2rkgGhfeRSAiED5aRkVGO5bS0NO1yTEyM9mdLS0v+
+OMPqlevnu/jnDp1ipYtW+Lp6cnu3btxdHR89aCFPPHw8OD48ePaxwe7du165Y6Bv/zyC5MmTWL4
8OEANG3aFLVanaNer169aNmyJQcPHmTFihWcOHGCVatWYWlpyfDhwxk5cuTrfCRBKHQiIRA+GuXK
lWPhwoW4ublx/fp19uzZQ5s2bQAYNGgQAwcOZMqUKdq7ey8vL2xtbV+0S/bu3Uv79u2pVKkS27dv
x8qqYKcgFnLn6OjI4cOH+eSTT2jcuDGbN2+madOm+d6PtbU1R44cwd/fn2PHjnH48GH69OmTo96t
W7dISkrCzc0Nb29v7t69C8Cnn35K165dMTc3p2zZshgYGODo6ChaiYT3jhipUPggWFhY4O/vr132
8PDIcac+bNgwKlWqxHfffUdMTAzjx4/Xvqv+1VdfMXbsWP755x+GDRvG0KFDOXPmTI7jBAQEkJqa
CsCGDRv45JNPqF+/Prt37xbJQCGwsrJiz5491KtXj08++YQNGza8sL6trS2lSpXSWffdd99hamrK
t99+i0KhYNy4cdo3GGxtbbV9FH766SeGDh3KmDFjSExM5I8//gCgUaNGrFu3jn379jFixAiGDh3K
2rVr38CnFYQ3S6LRaDSFHYQgvA9CQ0MpVqwYW7Zs4cmTJwwePJiuXbuybNky5HJ5YYf3UUtPT6dv
376sW7eORYsWMWDAAL755huqVKmibQUSBOHFxCMDQcijlStXIpPJuHjxIpMnT2bYsGEsWLAAAwPR
0FbYDA0NWblyJdbW1gwcOJDY2Fhu3brF9u3bRUIgCHkkWggEIQ80Gg1+fn5IJBJu3rzJhAkT6Nev
HyVLlnzhAEbC26XRaJg0aRLTp0+nc+fOrF+/nkuXLlG+fPnCDk0Q3nkiIRCEPDh9+rS2F7u/vz8P
HjwgKSmJoKAgihUrVrjBCVqrVq3i4MGDZGRksGLFCkxMTBg8eDC//PJLYYcmCO880dYpCHkwceJE
ACQSCWZmZowfP57Lly+LZOAdY2JiwpkzZ1ixYgVSqRSFQsGff/5Jenp6YYcmCO880UIgCHmwe/du
Tp8+zWeffYaDg0NhhyO8xIMHD9i5cyeLFy/mxo0b3L9/H1dX18IOSxDeaSIhEARBEARBvGXwvgoO
Dn7h9LvC25HbNLuCIAjvG5EQvIeCg4PxLVWKFIWisEP56JmamBBw65ZICgqRSI7fbSJpfn+IhOA9
FBUVRYpCwcIv2uLj+mpzwguv705oNEPmbSUqKkqc8ApJcHAwpXx9UaSkFHYoQi5MTE25FRAgviPv
AZEQvMd8XO0o5+VS2GEIQqGJiopCkZJC24kLsXP3KexwhGyig++wddoQkTS/J0RCIAjCe8/O3QcX
n3KFHYYgvNfEOASCIAiCIIiEQMi7dUevcTc0urDDEAThDdGo1ahVStQqJS97Iz1rXbVKiUatfktR
Cm+KeGQgsPHEDUq7O+Jb9MUD7mw6cRMrM2NKFHJHxhsPw9lz4R62FiZ0qeuPqZH+mQYPX73PiRsP
tcvujtb0blT+LUUpCO+fPfMncHH7UjQaNU0/n0GV9oNyrbvz55Fc3f0vkDmXR+kG7Wk36a+3FKnw
JogWAgG5VIrU4P2YoOf0rUe0+GY5EXFJbDkZQIcp/+Za98SNh5y/+xgjQxlGhjIMZdK3GKnwrsjr
3atapcrHPnOv++zOWd8ddm7baTSaHDFq1OqX3qUXtOZfzmLi/khK12+Xp/otRv3MxP2RTNwfKZKB
D4BoIRDIUKlQqZ+feDIvpKG42FrQrkZpDOXPL6RKlZoNx64THpdM62olcXe0ztexLgeGYWZs+Mqt
DAu2nWZcpzqMaFMdlUpNjVELOXrtAXX9i+mtX8vPnbEda7/SsYT3V2zofXb/OpaQG+fISFNQteMQ
Gg+bSnjgDXb9PJKIwBtYu3jQdMQMPCvWA+Cfz5rgUa4Wt45tRxEfQ8PB36HKSOPY8pkYyOR8Mm4+
JWo009b1qtKQGwc2kJacQNVOw6jTexwA6yf35t7pvRhIpTgU86XlmF+0HR7/+awJJao35dq+taTE
R1O96wjq9B7Hw8vHObT4B/r/tg/ITBD+6FuVTj8sx9Gz9Es/b7oimdvHdnB17xrq9BmPe9kaTxMK
/YmQxEAqZukUchAJgcC2U7eQGRjgW9SBBdtP89euc3So5cf+S4Es2XuRXT/0weBpC8K3Kw5Q178Y
GUo1v2w+yaGZA3Gzt3zh/sNiEll/7DprjlzD1FDG3CEtATh4JYhTN4P1btO+ZmlKezjmWH85KIwJ
nesAIJUaUMvPg8tBYbkmBBfvPmbOxuMUL2LHJ1VLIpOKRrGPwYZv+1CiZnM6fr8MQxNzIPMiu+n7
/lRq059eP2/j3qk9bP5hAMNXXsLYPPNvODHqMYMWHyPq4W1WjGxNxdb9+GL9TQLPHuDAwsnahADg
yd0rDFx4mJTYSP4d3xF3/xp4lK9Nl6mrAFApM7hzYhf7fvuKPr/u0m4X9fA2AxceRhEfwz+fNaZ8
y94Uq1CHDEUy4YE3cCrux/0Lh7FydHthMqDRaHh4+TjX9q4h6PxhvKo0oFaPURQtUw2AnXO+5Oqe
NXq37TlnCx7lar3W79jAQMrBhd+yZ94E7D1K0njYFIpVqPNa+xQKl0gIBB1zNp5g15Q++BZ1QK3W
UGPUQo7deEA9f08AOtb246uumXdUE5fuY9m+i0zqXj/HfhRpGew6d4fVh6/yIDyW9rVKs3xsR7yL
PG8ZkEsNMDLU/ydokMsjjLikVKzMjLXLVmbGxCTqH7GxfllPjAxlKNIymLflJAt3nmX7971FUvCB
S4gMJSEihHr9J+rcBSdEhKJIiKZqp2EA+NZvx6m183ly94r2Qla53SCMTC1w9a2Mkak5VTsNQ25k
gne1JmyZ+qnOcap1Go6JhTUmFtaUbd6dB5eO4lG+Nlf3ruHYsp+IDw8BwMTCWme7Kh2GYGxuhbG5
FfYeJYl/EoyFnTMV2w7k0o6lNP9yFpd2LKVyh8G5fsZre9dybPlM7NxL4N+kCy1GzUFmaKxTp9WY
X2k5eq7e7SUGr//4rOXoubQcPRdleirX9q1j47d9GLH2mjYBE94/IiEQtBJS0khOTdd2LjQwkODn
4cijyHhtndLuz+/ay3g4cuz6wxz7AZi98Tjztp5idIdarP2qK1I9F+EMlZq0dKXe7dVq/c9ObcxN
iEtO5dkQJ3FJCooX0f/4oZafB7X8PAAY37kuVb78g/N3QqnuW1RvfeFDIdH77F0iefqsXqPRJgpZ
fwaQGho9r28gRfZ02UAqzfn8P8sxNGo1EgMD0hXJ7J0/gZ5ztuJU3J/k2AgW9q+hs1n2YzzrO1C2
aVcW9q9BtU7DiQi6iU+N5rl+QgOZDAOZDFVGGsqMdNSqnN+jN91C8IzM0JgKrfpwdOkMYh8/wKl4
mQLZr/D2iYRA0LI0NcLCxIjrD8IpU8wJlUrNtQfh9G9aUVvn2v0ntK3hC8CVoCcUdbDSu68JnetS
vrgLaw5fpdKI32lbw5cudcvg5+GkrfMqLQQVirtw8HIQZT2dUarUHLv+kE51Xn4C0qBBrdYgeU86
TwqvztKhCDauXhxa9AM1un2BkZkFEokBFg6umNs6cWrNPCq27se9M/tICH+Ec4myr3ScU2vn4+BV
mpS4aK7uWU37rxc/7cCoQSozJDUpjsN/T83z/gxNzPGp2ZIN3/ahQqs+SAxyb8nya9gRv4YdCbl+
hqv71nJo0RQ8yteiTOPOeFVuiIFUyifj5vPJuPn5+kyZnRtVmQmVJrNzpIE08zv6LHF5FldmgqQh
XZHC9f3rUGWkYVPEM1/HE94tIiEQdIzvXIeu09bQpoYvlwLDcLG1oPbTu2yA7WduExabhFKl5vDV
+xz6aYDe/RjKpbSuVorW1UoRnZDChuM3+Py3HSjVahYM/4RyXi7UKVOMOmWK5Su+z9tUp9PU1TwI
j+VOaDTOtuba+A5eCUKRlkGrqiUB+H3HGWITFSjSlRy6EoR3EVsqexd5tV+M8F7p+N1S9sybwO+9
KpKWkqTtVNjh23/Y/ctYTv47F5sinnT8fjlGZpn9Bwykuh3tDKRSnr1SBxLthfEZ97I1WDmqDWkp
iVTrNIyi/tUBqN17LCtHt8HIzIJyLXrpbJfjGAbS54cAKrTuy5XdqyjXsneePqdbmWq4lamG8rM0
7pzcxfktizEytdDGkl/nN//Fvt+/BuDW0e3s+/1rBi48hFPxMuyc8yUWDkWo1+8rAH5uV5x0RTKG
JmY4evnR5cfVGJqYvdJxhXeDRPO232sRXtvFixepVKkSh34aUCBzGfSYsY5+TSrQtFIJAM7dCeXC
07cMWmXpiLfpxE3KFHPk1qMoIuOTaF7ZB1e7F3cozO5mcARGchnFXWxfOd7bIVHsvxSIrYUJ7WuW
xvhpK8Ox6w9QpGVoP8ffe84Tm5SKsaGMkm72NCpXPNeWh1dxJSiMBhOWcOHCBSpWrPjyDYQC9+y7
MODPQ2916OK/hzakxag5FClZocD2qcpI5/yWRcSE3qfFyNkFtt/CFHbnCkuGNhDfkfeEaCH4yP20
/iinbz1i9qDnzyur+LhSxcc1R90OtTJ7PPu42r/y8bL2QXhVJd3sKemWM4bsrQ0Dm1V+7WMJgj7Z
7/QLwvzu5TC1tKH7zI0Ful9ByCuREHzk7C1N2fB1d4rk805fED5mz8YLKEgjNwQU+D4FIT9EQvCR
E3fRgiAIAoiEQBAE4aUSo8IID7yOd7UmBVIvP9QqFfcvHiY1IY5iFetiZpP7nCOqjHQeXj5OuiIJ
tzLVMLfNfKsnOvguwddO6dQ1t3WiRI1mZKSmcP3ABp0y33rttIM1CR8PkRAIOkYt3EXLKj40qehd
IPXySqVSM2X1YXaevY2thQmTezTQjiGQXVySgulrj3L42n3sLU0Z1qoqn1QrBUDXaWu4/jBCp/6v
Q1vRuEJx5m09xcJd57Trq/i4snRMxwKJX/iwpSUnEB1856UX+rzWy491X/cg/slDbIp4sWf+BPrO
+w879xI56iVGP2HdpB6Y2zoiMZCyfebndJ6yimIV6pASH01owHlt3UdXT+FRoQ4lajRDkRjLvt8m
UrphB2155oiMIiH42IiEQNAxuUcDba/9gqiXV3/vvcDBy4EsHtmOGw8j6DN7I5d//wwLE6Mcdedv
O41fMUcGtajMjYcRDP51K2fnFcHN3pIFn7UmXZk5gExIVAKdf1xNjacDESWmpNGpth+DW1YBwEhM
diRko0iM4+GlY5jbOmLh4EpMyD08K9XHyMwSO3cfABIiQoh6eAcHT19Crp/BxtVLO5ZB1noF4dG1
00QE3WDYsrPIjU05tHgKJ9f8SuvxC3LU1aiUdJi8BJsixQA4+Nd3BBzZSrEKdSjqX137KqJGrWZB
j3KUb9FLu62xuRWfjJ1XYHEL7yeREHyEwmOTmLBkD7dDomhcoTgRccn0blSe2n4e/PDvIe2d/2cL
tlPB24Xd5+8SGp1Az4bl+Lx15kkla72CsPbINcZ3rkM5LxfKebmw4fgNdp69Tbd6OQeN+bp7fW0P
b1MjOSZGcp51+Hawev4e9IoDl2lfszRmxobadRamRvl+VVL4OCTFRPDP8EbYFfVGYiAlJS4aS0dX
PCvVJ+rhbc6s/x3vak0ID7zBvt8nYWJhjU0RT4LOH6Ll6J8pVbeNTr3s0hVJ3Di4Se+xze2cKVG9
aY71j66fwatyA+TGpgCUrN2KrdOG6t2HpaMbyvQ0Lu1cTmpiHPcvHKHZiBk56gWePYCxuRVFSj1/
DVClzODmoU3ITcxxL1sDI1OLPP3OhA+LSAg+Qp/9tp1iTtZMHNuRI1fv8/uOM3R+OtpfTKKClLQM
AKITU1h18AqzBzVHpdbQe9YGmlcqgXcRO5162c3dfILFuy/oLZv9aXNaVMl5B/UwIg6fLK8S+rja
8zAiTu8+JBIJC3ed49ctJ4lLSmX2oOY5LvJqtYZ/D13h71EddNYv3XeRNYevUtzFlnGd61C5RM7X
K4WP04Vtf1O8WhNajvoZgD3z/0dCRIjeuqqMNHr/sgOZoTHX9q3j5qHNlKrb5oX7V6an6zTbZ2Xn
5q03IUiJi8TU6vnQ3KZWdiTHRuSo94xalUFowHmSop6g0Wi0gy5ldXnXCspnGfhIbmxGiZrNCTx3
kNjQIHbOGkGvuduxL8CWDuH9IBKCj0yGUsWJmw9ZNaEzRnIZPq72rD58Ndf6n7etTqWnF81qpdy4
ExqlM0GRPgObVaZLXX+9ZbbmJrnEpUaWZahWucyAjIzc55zv0aAsLSqX4MztECb+s4+apd0p5mSj
LT94JQgzY0Od8RRGtK1Bv6YVSU1Xsvv8XTr/uIZzvw7F3kqMriZAzKNAvLNclN39q+fobPeMg2dp
7WRClg5FSE2Ke+n+ZYaGuPrqf6vH3M5Z73ojcyuSosO1y2kpSRhnmywpK0MTc23T/+l1Cziw8Fu6
zVinLU+OjeT+hcO0HPOLdp2JhbXO44J9v0/i9Nr8D3ssvP9EQvCRyVCpkSDBMMvzc1Mjw1zrm2dp
bpdLpWQo9c+vntXfe87nu4XAxdaCR1HxeD0dwfBRZDx1XzCssYVJ5rwL7o7WrDlyjZM3g3USghUH
LtOrYXmdbSxNjbA0zeyT8Fnraqw7eo2rD8JpWM7rpZ9J+PCZ2zoS+/i+djkmy8/ZZR+UKC/jvb5K
C4GjZ2luHdmmXX50/XSuUyInRj/BIktiYWplhzI9TafO1T2r8a7eBFOr3EcKNbd1Iin6yQs/i/Bh
EgnBR8bUSE7xIrasOnSFXg3LczkwjPN3Qwv0GK/SQtCicgkW/XeeWqU9CAyL4fDV+/zYT39P7Tkb
jzOwWSWszU0IeBTJlaAwJnatqy2Pik/m4OVA5gzKfba407cecf9JLF7ONrnWET4u5Vr0YsWoT9Bo
MpPma/vW4lRc/9/xqzC1ss13x70SNZpxYOG3bJ7yKY5epTm9bgEdv10KPO+TUL5lbyQSCcFXTnB1
7xq8KjVAkRDLxe3/0OyLn3T2d+W/VTTN1q8gIuhmZqKi0RATEsjFHUvp+N2y1/qswvtJJAQfoblD
WtJ39ka+WX6AUm72lCpqr9MS8Lqy3onn1Rdta9Bz5nqK9c0cw/3r7vW1/QLmbj5BXFIq3/duBEAx
Zxtqjv6LtKePFMZ2qq19rAGw+sg1GlUonuNRQMtvlvMwIo7UdCUyqQHTBzTVaVUQPm6OXqXpPnMj
AYc2Y27nRMXW/YkPz+xDYGHvgne1xkBm5z2vyg2125nbOmnLstYrCAZSGX1+3cnFbf+QFBNBx++W
UaxCHeB5i0P5Fr1AIsGvYUcs7Itw58QuZEbGdPtpvc5cC4nRT/CsVB/PivV0jpEU/YTQgPOZM0La
OdN33m4cvfS3QggfNjG50XuooCY3SlSk8SginnY/rOLU3CHYWZoSm6jA2FCGiZGcmMQUTI0Mta8X
Zi3L+nNBik1UYGIk13mlMSElDbVajXW21oW4JEWOdc/2IZdJMTfRTXLCY5NQqtWYGMqwtTB97VjF
5EaFr6AnN7qy+1/UKiUJESFc2LqELj/+i5tf1QKI9OMkJjd6v4gWgo/QllMBTFq6jwylinSliql9
G2NnmXmBtLF4foHNftHMWpb154Kkb7+5tTboSwZy2weAk435qwcmfBQeB1xArVJiam1PtxnrdF7N
E4QPnUgIPkJNK3pTxccVudQAByuzAp+1TRDeVy1GzSnsEASh0IiE4CNkaiTHtICb+gVBEIT3m8HL
qwhCwbj5MILI+OTCDkMQCt1/v4wlIuhmYYchCDpEC4Hw1vy0/hgdapWmbQ3fwg4FgJM3g3G2MdeO
fSAIb0tE0A3SkhMKNYbTa+dz+8QuAKp1Gk6puq21ZUkx4ZxeO5/IB7dw9CxN9W5fYGZtn9uuhA+E
aCEQPkobT9yg67Q1rDhwubBDEYRCUbL2JzQc9C0yQ2MSsw1EtG5SDyzsi1C10zDinjxk/dc9CilK
4W0SLQQfoVuPIgmPS0KjyZwC2MzYkNshUYTFJGIok+LlYoOzzfPJTa4/CMfF1oJ0pYrQ6AQqeLkg
lRpwOySK9Awl/p7OOeqmZSiJjE/Gz8MJmVR/3pmaruTWo0iMDGWUcrPX6dyoL8aCEhGXxOL/ztO9
fs6Jk4SPx70z+7i0YzmKhGg0Gg1dp63F2NySg399x6PrZ5AZGuNU3I+aPUZrR/bbMfsLvKs25u6p
PaTEx1Cr5yg0GjWn1/6GVCaj3oBJ2BX11tb1qdmS28e2k5acSOV2n1KsYt0ccSjT0ziz4XceXTuN
kakFVdoPwq1MtRfGWBBsXD2xcfXUO2phr5+3YWiSOY6HU3F/5nUpjVqlxEAqLhkfMvG/+5HpM3sD
Nx5EUNTBCokEfh3aCjNjQ/ZfCmT/pXsoVWruhkYzqkMthjydJnjq6sMkp6YTm5RKkiIN7yJ2uDta
celeGBFxSbSuXooZA5pp6ypVakKiElCqVFibGbP1u145Lujn74Yy5NetOFibEZeUip2lCRu/7oGx
oSzXGLMLCoshODJe7+cs7e6Ao7X+1wzHLt7ND30as+10wOv8KoX3WGpSPNtnDKfZFz9hYV8EAEOT
zNds/Zt2o0SN5qiUGdw7vYf/5o6m43dLAQi/d52IwJvU7j2WqIe32TC5Ny4lK1Cp7UAeXDzKztlf
0ufXndq6jwMuULffV6TERbHxu770/30/tm7FdWLZNmMYNi7FqNZ5OElRT9jy42B6z92BkbllrjFm
d2LVz9w7s09vWbMRP2mnZ86rZ8kAwP0Lh3EtXUUkAx8B8T/8EclQqjh0OYi7S0brDPwDmWP7d6hV
mgfhsUTEJTNu8W5tQgDg5+HIjAHNSE1XUmboPOr6F+PnwS2JTkjBf+h8fuzbBOnTlgA7S1M2fN0d
tVpD71nrWbb/EsM/qaZzvC//2MkX7Wrg4WgNwMz1x9hy6iYda/nlGmN2J24Gs+nEDb1lYzrW1psQ
rD1yDU8nG6r4uIqE4GMnkZCalICTd1ntXT2AWqXi8n8riX8SjDI9VTta4TP1B0zEq0pDfGo259Tq
X2g4+DscipXCvWxNfulYSqdunT7jKVXnEwCiHt4i4Og2avUYpS1PTYrn9rEdFPGtRPC1UwBkpCl4
dP105kRLucSYnW+9triXram3zNqlWL5+LVmF3DjLseUzdSZIEj5cIiH4iMhlUjrW9qPc8AVUK+VG
2xq+dKzlB8CPqw/zz76LlChih7GhjNgkBWkZSozkmX8i9fw9ATA2lFHE1oJ6/sWAzIu/qbGc+JRU
7UBGzyYvMjCQ0KKKD6duPtKJIzk1nTuhUWw5+byXtZFciszA4IUxZlertDtFHaz0lvm45pyRMTZR
wfS1R/hpYDMOX71PSFQCUgMJNx9GUNrDMa+/RuEDYGxuRZepq7i0czmn1vyKsYUN3X9aj7G5FavH
d6R6188p07gzyrRUtk4borut5fPhrqVyI0yeLssMjVCmp+rUNbN20P5sau1AWpJuR0JFfAxyYxMa
DvpWZ72Nq1euMWadDvmZgCNbC7SFAODhlRPsmjOSLj/+i62rmADsYyASgo/ML0Nb8VVsEsdvPmT2
huMAtKvuy+87znD9zy+wsTAhOiGFEgPn6szgZmCgO3iRwQtmewuPTdL+/CQ2CStzY526JoZyjOQy
5g5pqXcuAX0x6ksK8ttCkKhIw9PZhj93ngUgMCwGiUTCjrO3RULwEXItXQXX0pmtYKvGtOPBpaO4
l62FSplO5XafIjM05vyWxa91jICj23AvVxNlehp3T/5HtS6f6ZRbObsjMzIlMTqM0vXb5ylGffUK
uoUg6NxBdv86jq7T1mDnXiLf2wvvJ5EQfETSMpScCsi8WzeSSTGSZ06BLJUaYGNhwpK9FyjpZs+S
vRdzXPDz448dZ7A0NSJDpeLPnWdZP6mbTrmBgYQBTSvRe9YGvmhbA4enkxCV93LGxEiuN0Z9ejcq
T+9G5fMcl7ujNZsn99Quf7N8PzIDA8Z3rpOPTyd8CKKD77Jj9hcApCbGARo8ytfBzNqeomWq81vP
SphYWGHhUOS1jhMf/og/+1YjLSUR5xLl8K3bVqfcQCql/deL2DptCMeW/YSxRWaC3G7SIpRpCr0x
6mPrVjxH34SXCTi8hbObFhLz6B6Pb13i5qFNtJ7wG7auXmz4ti9mNg7a4wN0mfqvtjVE+DCJhOAj
kqRI59ctJwGwMDGiX5OK2jvvleM6M3/bae49juGz1tUwkkuRPm0V8C/mpJ3rAKCyjyvmJs/nF6hZ
2h257PmFe2yn2lwODCMiPpk/RrShQvHMk6qfhyOO1pkX/+97N6TUYXv2XLhLdIIC0DClT2NcbC1y
jbGgFXexRWog3rz9GFk4uGQ200vA2MwKe4+SSJ7+LXSeuorIBwEYmVpiYe9C2O2L2u0+GTcPmyLF
tMudp67CxDKzl76BVEbvX7brHKd277FY2LuQnpyIbVFv7Zs0LUbOwcrJDQCP8rX57N/LxIQEPr3w
g6m1HRq1KtcYC4JbmWqY2znrrDO3dQKg+8z1kG3aO0NTMRfIh07MdvgeKqjZDt+EbtPX0r9pRZpV
+vCbGcVsh4WvoGc7LEh/D21Ii1FzdKYg/tiI2Q7fL6KFQChQ2VsTBOFjlb01QRDedSIhEArUpO71
CzsEQXgnOBUvU9ghCEK+iAeogiAI+ZAQ+TjH64WC8CEQCYGgV2h0Aj+sOlTYYQjCO2fzlIGE3b5c
2GEQHx5CTGgQqdnGNkiKCUeVkZ7v/WnUahKjwnJsmxgVRkxoECnxMa8Vr/DuE48MBL3ik1PZfeEu
k3s2KNQ4bodE8fOmEwD88XkbDAwkhMUksnTfRaITUqheqigdavnlGCchN0PmbdX+/Gx/kDm/wTfL
DwAwpU+jXIc9FoR3xerxHclIU1B/4Nf4N+nC/QuH+W/uGDLSUklPSaRG9y+p3WtMnvZ17/Q+dsz6
HImBFFVGGi3H/KodYfHQ4ikEntmHf9NuNB425U1+JKGQiRYC4Z0WGZ/MtQfhNCrvhUQCUfHJ9Jix
DiO5DB83e2ZtOM7Pm0/keX+NyntRw7co649dR53lBRtTI0Malffi2PUHJCnyf3clvF9SkxJIjovS
WZcUE05aSiIAidFPiAkNIiEyFI1anet+4sNDUKuU2uWEiJAcd9jJcVFkpCkKMPrnes7Zgn+TLgBE
P7pHr7nb+HL9DQb8eZCjS6ejSIh96T40Gg3bZgyj5Zhf+XL9TXrM3sKeeeO1j0Xa/O93avUc/Ubi
F94tIiH4wM3ZeJzrD8K1yyGR8Xy9bD8AcUkKhszbytB5W/nqn70cv/FQ7z4CHkUyb+sp7fL9J7HM
2nBMuxwZn8ysDccYtXAX/+y9QIZSVaCfwcnajC51/ZFIJJgaG7Ljh96M7lCLwS2q0LdJBW48jMjz
vrrU9ad9zdI51pubGNKlrj8WWcZXED5ckQ9u8u+4DtpljVrNP8MbkxSd+V05unQGayZ0ZtmIFvza
2Zf7Fw7r3c+qMW1JiHysXV47qQfRIfcACLtzmT/7VuPvIfX5tVMp9i74Ktd4kmMjiQkN0vsvr8nE
s9EVo4PvEnzlBLauxfM0dkBacgKKhBi8Kme2Bjp7Z37Xgq+eesmWwodGPDL4wBkZyliy9wI/D24J
wL+Hr2rLDOUyGpXPHKM8OlHBl3/s5K8v21KphKvOPsJjkzh67QFftK0BQFRCCgcvBzGuUx1iExW0
/X4VHWuVpqJ3EfZdvMfFe2HMH/5JjlgylCo+/32H3jidbcz5vnejl34eUyM5AMMXbCMuKZWYJAUL
9BxLEF6kaJnqKNMUPLl3DWdvf+5fOIylg6t2AqFWY35BlZFOUnQ4obfOc/Cv7xm4sH6e96/RaNg6
bQiNhv6AnXsJlOmpbJnyKcFXT+FetkaO+mfW/8ato9v17AnaTlqIq2/lPB33/JbFXPlvJamJ8bQa
9ytSmfyl2xibW+Hg6cvhv6dStll37l84REp8NIlZEh3h4yASgg9clzplqDV6EdP6NcVILmXtkWus
GNcJyLy42lmasv9SILGJCsyM5Ry59iBHQvAi/x6+ilqt4U5oNHdCo5FKDdhx9rbehEBqYKBNQLKz
NM3fnXnDcl5EJqTw9+7znLgZjHeRnBO+CMKL+DftxrU9q3H29ufqntWUbd5DW3Z85RxOrf4VI3NL
pDJD0pL1T7Odm4TwEGIfP2DfbxN11ifH6m/Nqtb5M8q36qO3zMI+74OP1e07gbp9JxBx/ybLv2iJ
S4ny2Lh6vnS7zj+s5NDiH9jy4yC8qzXBuUQ5nSmQhY+DSAg+cI7W5lT2KcKuc3dwsjbDysxIO5HP
vkv3GLdoNwObV6aclzNpShWJKWk59pF9WoOsg1uGxSTi42qnc6Fv9XS2w+xUajUHLgfpLXO2Mad5
Zf3b6dOpTuY73n7ujoxcuJO+jT/e0eCEV1O2aVeWDG9CrV5jCDp/iBaj5gCZ/QtOr53HsBXnMbd1
JC7sIYsH19O7D6lcjlqZoV1Of9oHQWZsgoFUxuAlJ5AZGuvdNquCaCFQq1QYSDOHEHf0LI2Vkxux
j+/nKSGwcfWkw7f/AJASH8P5LX/jKMZR+OiIhOAj0L1+OVYevIyDlRk9Gjwf3vXC3cd0rO3HiDbV
0Wg0rD1yHfRM+mdjbkJI1PNXm87dCdX+XKaYIyduPKRdjdIYvmAiIiiYFoIbD8NxtDbXToj0MCIO
W3OTPG0rCFlZOrrh6FmK7T99RvGqjTEyswTAQGqARq3h8a2LmNs5cXTpjFz3Ye9RkvNbFlG+ZR9u
n9hJfHjmxFxm1va4l63B1mlDqN71C+2kQFZORfU24zcc/B0NB3/3Wp9n3aTuVOkwGHM7F+6d2UtS
dDguT4dNViTEolYpMbNx0LttclwUackJpMRGcmTpDErUaKZ9fCJ8PERC8BFoXqkE4xbvRqlSM7VP
Y+36huW86PTjau6ERPEgIi7X7f3cHZFJDWg2aSkWJkYo0p/fEXWuXYadZ25T5cs/qOhdBEOZFB9X
O8Z0rJ1jPwYGErrU9X+tzyKRSGj/w7+42VuSmq7k2oNw/hn9vHPY+MW7GfZJNTyd9c/K9u2KAzyK
zGz+Hb5gG14utvyvS93Xikl4f1Vs3Z+Df31Pq3HztOsMTcxpOXoux5bPxMjUgnLNe2g7GwJYOhRB
ZpR5199w8PfsXfA/dsz6Av8mnfGu1hSZPDO5bf/NEk6snM2eeRNITczs7d995sY3Npxx/YFfc3TZ
T8SHP8Le3Yces7doE5FTa+ahykijyWfT9G57fvNf3DiwEbmxKV5VGlK374Q3EqPwbhMJwUfAUC5l
yaj2KNKV2Fg8v5uuWtKNIzM/5cbDcHzdHVGq1KRnZL5C5WZnybdPxyCQSg3Y82Nfjt94iIOVGR6O
1ly5/0RbtmJ8Z64/COfu42gylCrt3fubUNrdkT0/9uVUwCMMDCRU9i6CpVnmyTk6IYVDV+8zuWfD
XLev4VsUPw9HmlfOnHxJzLvwcStVtw2l6rbJsd6vUUf8GnXULvs37ar9uf03f2t/tilSjK7T1miX
q3QYov3Z2NySRkN/KOiQdSSEh2BqZY+xuSXOJcrSZeoq/fUiQ2n6+fRc91Ov/0Tq9Z+otywxKkwM
SvSREAnBR6KWn4fe9Z7ONnrvpi3NjHVmLDQzNtRZblhOt+m/TDEnyhRzKqBodd16FMmQeVu1AwmZ
GRvSuELOud/TMpSsGNcJcxPDXPeVWz+FZwMTPYlNKrC4BeFNsnJyY9fPo6jTd4J2LILctJv01ysf
59DiKYRcP0P5lr1feR/C+0EkBMI7zcfVTvs6YvbOjdkVsbPkVV82eDYwUaPyXmKUQuG90H3mxrdy
nDb/+/2tHEcofCIhEN5pjtbmr93vIC+eDUwkCILwsRIjFQqCIACxjx9wde+al1f8iEQ/usf1AxsK
OwzhLREJwQfuZnAENUe/+vPDj9WlwMc0nPD3yysKH4y4sAdc27u2sMN4ZemKJI4uncHRpTM4tWZe
jvKM1BQu71rBqTXziHp4O09lMSGB3BAJwUdDJATCB8G284/af0qV7mQ0+y7do+Lnv1Gkx0/0mrme
hCyDL72oTBDeRynxMTkSAo1Gw8rRbbi2bx1xT4JZ+nlTwu5ceWmZ8HERfQiED0LM+knEJ6fi2W+O
zvrk1HSG/LqVuUNaUqeMByP/3MXsDcf5oU+jF5YJH7Z0RRK3j+0kLjwYjUpFzR4jdcoTo8K4tGMZ
SCSYWTvgU6uFdghhjUZD4Nn9hAdeR5WeRpFSlfCu3iTX9QUhNSmBsNsXKVahLhID/fdxhibm1O33
P6KC73Dz0CadsvvnD6FIjGPo/D0YSKVYORXl9Np5tP/m7xeWZXfr6HYkUikla7UskM8lvFtEQvAB
WXf0GnM2nSAoLAaVWsPpX4bolIdGJ+A/dD4AthYmfFK1JHMGtUAqNSAsJpHBv27hwt3HpGYoaV2t
FMvGdsx1/ZvyIDyWNUeuceneY9ZO7Pba+zt0JQgvZxva1vAFYEzHWvT4aT0/9Gn0wrKs4pIU9J61
gZZVSzKsVdXXjkkoXMlxUfwzrBEOnr44eftjYPCCETY1GsIDr3Fi1RwG/HkQc1snzm/+i8u7VuBd
ozlS6fNTaG7rs0tNiufshj/0llk5u1Muy5wKWQLh1Jp57Jz9JX6NOuHftCv27nkf6jvszmWKVaij
HdrYs1J9Lu9c/tKyrI4tn0nIjbN0/G5pno8rvF9EQvCBOHs7hK+X7WfpmI5ULemGTJp5F3Ez+Plk
Kq52lsSsnwRkDuIzauEuNp+8Sac6ZVi2/xJ+Ho6sn9QdY8Pnfxa5rc8uNV1JkZ4/6S0rUcSOM78O
zXXbhJQ0tp4KYM2Rq0QlpNCpth8zBzZ/7f0ChEQl4Olsq132dLYlPDYJpUr9wrJnHkXG03vWeka1
r6VNHIT327lNC/GoUIfW4xfkWsfC3oWSdT7h4eXjma0Etk4EnT9E2abdiHxwC59aLanVc7TOPAW5
rS8IxuZW9Ji1icToJ9w4sIEtUwchlRvi37Qbfg06aEckzI0iIQZjcyvtsomFNSnxUS8tA1CrlOyc
/SVqtYqu09Zg8IJkR3i/if/ZD8S+S/fo0aAcNUu751pHkZbBqIW72H85kJjEzDnWSxa1B8C3qAPf
rjiAqZEhdcp4UM/fEwMDSa7rszM2lGmTjbxSqdQMW7CNM7dDaFG5BD/0bpRjpsVX2W92OuMXZJmY
6WVl4bFJtPluJX983obqvkVfKwbh3RH3+AHu5Wu9sM6dE/+xa+5oStVpjYmVDVKZjNSEzOGHa3T9
gt3zxjG3vQ9FSlWk/sBJuJaukuv6gmRh50z1Lp9Tvcvn3Di4kf/mjuHWkW30+nnrC7czsbTVzrMA
oEiMw9TK/qVlAOH3rvPk7lUGLT4ukoEPnPjf/VBo4CXj9rD8wGUSUtI4MWcwDlZmzFh3lAylCoC2
NXwp7mLLf+fvMH3tURb9d55//9cl1/XZveqd/PNrsASJnpGHXreFwM3ekg3HrmuX74fH4mRjjkxq
8MIyACtzE9zsLdl36Z5ICD4gNq6ePA64QMVP+uVa597ZfdTuNYbK7T4FIPjyCZ3tu/+0gYw0Bdf3
rWPXz6MYtPh4rusLUmL0E24e3Mi1feuRymTUH/g1fg1f/gjP2accV3b/q50R8f6Fwzj7lHtpGYBL
yfL4N+nCv+Pa023GOiwd8j49uvB+EQnBB6JppRL0mrmeZpVLULmEq/aillVqegaGcinmJobceBjO
v4ev0Ln28ylOyxRzorS7I3X8itFn9oaXrs/qVe7kpVIDFo1sR0JKGltO3eTrZfuJTkyhc50ydKlT
BndH69duIWhQzosRf+xk66kA6pYpxpyNJ+hQq/RLywCM5VJWjuvMp79s5n9L9jK9fxO9SYvwfqnc
fjBLhjZk3dc9cSruh0RikKNTYZFSFTm27CcSIkJ4cvcqsY/va8uuH9hAzKN7qNUqQq6fwam4/wvX
Z2dsbkXdfv/LV8ypSfFs/mEA0Y/u4dewI+2+/ktvH4KT//5CQuRjMtIUHF06Azv3Evg17IhX5YYY
m1vx77j22Ln7cOPAenrM3gLwwrJnSjfogMzQhH/HdaDb9HVYu+gfCl14v4mE4ANRxceV73s3ZMTv
O7j/JBa1Jmenwl4Ny7PvYiAlP/0FX3cH6vk/nyf9iz92sPLgFaQGEoo52TDr0+YvXF+QLE2N6NOo
An0aVeD+k1jWHLnK2MW7WZePToXVvvyTu4+jAXDsNp1KJYqwb1p/zIwNWTiiDROW7OVJbCINy3kx
7ulMjC8qe8ZQLmXJ6A4MX7CNkQt3MXdwS72PTIT3h5m1PYP/Ps7t45nTFWvUmX1GrF2KaScxKt+i
F2bWDkQH36FWrzGo0tMwMrPQ2Y/M0JhKbQfik63HfW7rX4+Eal0+x7NivVzfMnjG1MqWGl1H6G4t
kdDr523cOLiR1MQ4+s7fg0OxUi8ts3Urjl+jTgD41GqBkbkl9y8eoUKrPgX42YR3hUSjyfbgVHjn
Xbx4kUqVKnHopwGU83Ip7HA+WleCwmgwYQkXLlygYsWKhR3OR+nZd2HAn4dwydLMLbwbwu5cYcnQ
BuI78p4QAxMJgiAIgiASAkEQBEEQREIgCIIgCAIiIRAEQRAEAZEQCIIgCIKAeO1QEIQPQHTwncIO
QdBD/L+8X0RC8B67Expd2CF81MTvv/DZ29tjYmrK1mlDXl5ZKBQmpqbY29u/vKJQ6MQ4BO+h4OBg
fEuVIkWhKOxQPnqmJiYE3LqFu3vuc0gIb1ZwcDBRUVEvr1jAzp49y7Bhw5g1axYNGzZ868fPi9TU
VNq1a0f58uWZMWNGocRgb28vvh/vCZEQvKfe1kkwICCAXr168c0339CuXbs3frxXpdFo6Nu3LxqN
huXLl7+1IYbFye7jpNFoqFq1KlKplFOnTr3TQ1ovXryYQYMGcf78eSpVqlTY4QjvMJEQCC/UpEkT
QkNDuXr1KjLZu/2E6fDhwzRo0ID169fTqVOnwg5H+ICtX7+eLl26cPjwYerVq1fY4byQUqnE39+f
okWLsnfv3sIOR3iHiYRAyNW+ffto2rQpmzdvfqdbB7Jq0aIFQUFBXL9+HblcXtjhCB+gjIwM/Pz8
8Pb2ZteuXYUdTp5s3ryZDh06sG/fPho3blzY4QjvKJEQCHqp1WqqVKmCkZERJ06ceKebRLO6cuUK
FSpU4I8//mDIENHRTCh4f/75J8OHD+fSpUuUK/d+zJ+g0WioWbMmGRkZnD17FoOXTJAkfJxEQiDo
tXbtWrp168bRo0epU6dOYYeTL7169eLgwYPcu3cPU1PTwg5H+IAkJyfj7e1N48aNWbFiRWGHky9H
jx6lXr16rF27li5duhR2OMI7SCQEQg7p6emULl2aUqVKsWPHjsIOJ9/u379PyZIl+f777/nqq68K
OxzhAzJt2jS+//57bt++TbFixQo7nHxr1aoVd+7c4ebNm+KRmpCDSAgEra5du+Lj44OLiwuff/45
V65cwd/fv7DDeiVffvklS5cuJSgoCDs7u8IOR/gAREdH4+XlRf/+/fnll18KO5xXcvXqVcqXL89v
v/3G48ePuXPnDmvXri3ssIR3hHiQJGgFBgYSGhrK999/T+/evfHz8yvskF7ZpEmTUKvVTJ8+vbBD
ET4Q06ZNQ6PRMGnSpMIO5ZWVKVOGXr168f333xMSEkJQUFBhhyS8Q0RCIGilpaVx8+ZNYmNjKVq0
KGZmZly7dq2ww3oljo6OjBs3jvnz5xMcHFzY4QjvuYcPH7JgwQLGjRuHg4NDYYfzSq5evYqZmRlF
ixYlJiaGgIAA0tLSCjss4R0iHhkIWsWLFyc4OBgXFxcePXrE2LFjmT59+js//kBukpKSKF68OC1b
tuSff/4p7HCE91i/fv3YvXs39+7dw9zcvLDDeSVKpZL//e9/zJkzh6JFixIWFoaHhwf37t0r7NCE
d4RoIRC0IiIiUCqVKJVKDhw4wKxZs97bZADA3NycyZMns2zZMq5fv17Y4QjvqWvXrrF8+XImT578
3iYDADKZjNmzZ7N//37t9zwiIqKwwxLeIaKFQNBycnLCzc2Nffv2YWtrW9jhFIj09HR8fX3x8/Nj
27ZthR2O8B5q3bo1AQEBBAQEfDA982NiYmjSpAkhISGEh4cXdjjCO0IkBIKWRqN5bwYgyo81a9bQ
vXt3jh07RvXq1Xn06BGenp6FHZbwDrt//z5Fixbl1KlT1K1blzVr1tC1a9fCDqvAfajfeeHViIRA
+OCp1WoqV66MiYkJY8eOpWfPnsTHx38wd3tCwcrIyMDKyopVq1Yxa9Ys0tLSOHfunBjdT/jgib9w
4YMXGBjIlClTOHnyJCdPnkShUJCamlrYYQnvKIVCgUKh4OTJk5w6dYopU6YQGBhY2GEJwhv30bUQ
FNbc6YKutzVtsEqlwsnJCQ8PDwwNDQkJCSEkJITIyEjs7e3f+PGF909kZCSOjo64ublRtGhR0tLS
ePjwIeHh4Uil0rcSgzhPvRs+tunN398u5K8gODgYX19fUlJSCjuUj56pqSkBAQFv/MsmlUrZu3cv
PXr04MaNG9r3rkULgZCbZ38bzxJHT09P9u7d+1aTAXGeeje8rfPUu+KjSgiioqJISUlh5cqV+Pr6
FnY4H62AgAB69epFVFTUW/miVaxYkYsXLzJ27Fj++OMPABITE9/4cYX3U9a/jYEDBzJr1qy3OkmW
OE+9G972eepd8FElBM/4+vpSsWLFwg5DeItMTU35/fffqVSpEpMnT8bJyamwQxLeUc7OzhQpUoQf
fviBgQMHFloc4jwlvG0fZUIgfLwGDhxYqCd54d1na2tLaGhoYYchCG+deMvgJSIiIlAoFIUdhiAI
whslznWCaCF4icGDB/Ppp5/yySefFHYob51arSYiIgJ7e/sXDmEcHh6ucyKxsrLCxsbmpfsPCwvj
4sWLBRKr8Hr09aYWPd3fvLfRiz0yMhIzM7OX9oMYMGAAQ4cOfSfOdREREVhYWGBiYpJrnbi4OOLi
4rTLxsbGODs7v4XoPlwiIRD0unLlCm3btiUuLg6ZTMbq1atp0qSJ3ro9e/bk+vXrGBsbAzBs2DAm
TJjw0mN07tgRhZht7Z1gamJMwK3b2otTcHAwJUv5kqoQPd3fJGMTU27ferO92L/99ltat25NixYt
3tgxCkpMTAytW7fm2rVrKJVKpk2bxsiRI/XWnT17Nr/99htWVlYAVK9enTVr1rzFaD88IiHQQ6PR
EBcXl+tdbnx8PIaGhjmy16zbZc1wIyIiMDc31/6ctUNbVFQU1tbWeu/AX1T2Mmq1Go1G88qvSn3x
xRcMGTKEr776ik2bNjFkyBDu3buX62htK1eupHHjxvk6hiItjfkdvSlhn/tdgPDm3Y1SMGLjPZ3e
1FFRUaQqUvAeNB8TlxKFHOGHSRF2l3uLRrzxXuzff/89ZmZmOuuio6OxtrbWe35QqVQkJSVpL7T5
lZGR8cqjgP700084OjoSGxtLYGAg1apVo2PHjhQtWlRv/TFjxvD111+/0rGEnERCkM2FCxdo164d
KSkpeHt761yMAwMD6dmzJ/fv30ehUNC2bVuWLl2KVCrl3LlztG/fntTUVIoXL45MJuOrr77ik08+
YfDgwdja2rJ79278/f3Zs2cP+/fvZ9CgQaSlpZGSksK3337LqFGjAF5Y9jK3b99m+fLlrFq1iuPH
j+Pm5saTJ09yfe/ezc0tR8IRHx/PiRMn2LFjBwAdOnRg5MiRXLlyhQoVKujdj0KhIDo6Gjs7uzzF
+UwJexP8i7y/M8h96ExcSmDu4V/YYQivYdiwYXTr1o1OnTpx6dIlunTpQkxMDBkZGcyYMYPhw4dr
627atIlPP/2UxMREWrZsyerVq/N0QxIREcG///7LsmXL+Oabb+jQoQOxsbHEx8frre/g4JAjSQHY
tm0bv/32G1KpFB8fHxo3bsyOHTsYNmyY3v2oVCrCw8NxdHQUczIUANGpMJshQ4YwadIkoqOj+euv
v7hw4YK2bODAgQwbNowzZ85w/vx5Hj16xPr167Xbfffdd0RFReXYDjK/MPfv32fPnj0kJCQwbNgw
li9fzsmTJzlw4ACzZ88mODj4hWW5iY2N5c8//6RGjRp07twZS0tLbTIAMHLkSOrXr6/335MnT3Ls
LzQ0FBsbGywsLLTr3N3dCQkJ0Xt8Z2dnvvzyS7y9vfHy8uLw4cN5/n0LgvD2DBgwgC+//JLo6GjO
nDnDxIkTuXPnjrY8NDSUhw8fEhkZyePHj1m2bFmu+0pLS2PDhg20bt2aqlWrEhoayrJly+jQoQMA
f/31V67nnYMHD+rdZ2hoKB4eHtplDw+PXM87NjY2LFu2jLJly2Jra8vChQtf5VciZCFaCLJIS0vj
+vXrDBo0CIBy5cpRq1YtIHMa3RMnTvDgwQOdbSIiIkhLS+PmzZsMGDAgx3bP9OzZEyMjIwAuX75M
SEgIvXv31pbL5XJCQkJ48OBBrmX6mhUnTJjA0qVL6d27N3/88Qfly5fPUeeXX37JtYVAXyccQ0ND
MjIydNZlZGRo489u5cqV2p8XL15Mt27d9CYagiAUnpSUFK5fv87QoUOBzHEOGjZsyJkzZ/Dx8QGg
X79+2u95v379OHnypN7XdFetWsXIkSNp0aIFX375JQ0bNszxOHHw4MG5zhDp4OCgd332c09GRgaW
lpZ6644ZM4YxY8YAcObMGRo3bkzjxo0pXrz4i34NwguIhCCLZ01jqamp2uasZ6OWSaVSZDIZp06d
wsXFRWc7lUql3e5ZT96kpCSdOln7GxgZGeHq6srdu3dzNHOdOXMm1zJ9ypUrh4eHB0eOHKFo0aIU
KVIER0dHnTojR47k9OnTerfP2pLwjKurKwqFgtDQUFxdXcnIyODu3bt5mjK4V69eDB48mISEhFy/
yIVJqdJw/H489b2tC6Refj2MSeVhbCp+zmbYmb34OWt+6r6v4gOOY168ElLDF/cjyWu9/MhIiCL5
0U2MHYth7PDiZ/j5qfuuksvlSCQSUlJStN/NxMREnXNTcnKy9ufExERtR+HsPD09qVKlCqdOncLD
w4OiRYtSsmRJnTp//fWXdmTQ7ObPn0/r1q317vfGjRuUKlUKgJs3b9KnT5+XfrZq1arh7e1NYGCg
SAheg0gIspBKpbRo0YLPP/+cMWPGcOjQIW3Tv1QqpXv37vTp04cpU6Zo76ydnZ0xNjamSZMmjBw5
ki+++IIjR45w/vz5XC/oFSpUwNjYmC+//JJBgwZpm+Y9PDxeWKZvfz169KBHjx4EBASwbNkyqlat
SunSpenduzedO3dGJpPlu+etiYkJnTp1YuTIkUyaNIkVK1bg6+tLiRKZncuePHmCubk55ubmqNVq
7eOMuLg4fv31VypWrPhOJgMA6So1ay9FvPRCn9d6+fH36TDmHHpECQdT7kWlsKhrSWp66u+4lZ+6
77PI05sxdS310gt9XuvlVdz1I9xZOAzTIiVIeXwXj45f4VS/92vXfZfJ5XLt+W38+PGcOnWKCxcu
UL9+fW2dOXPm4OvrS0ZGBr/++iuLFi3Su6+aNWuya9cunjx5wsqVK+ncuTPGxsb07t2b3r17Y21t
zYQJE/L0tlFWffr04fvvv6do0aJcu3aNixcvsmnTJiDz0ahardb2UwoNDSUjIwOFQsG2bdsIDg4W
Izu+JtGHIJtFixaRkZFBz549CQ4Opl+/ftq7/t9++40aNWowYsQIGjRoQP369bUJw+LFi0lMTKRn
z548ePCAWrVqYWtrC4Cjo6POO8CGhobs2bOHlJQUevTooX2ulp6e/sKyF/H19WXGjBkEBQUxcuRI
duzYQXh4+Cv/HubNm4exsTFdu3bl7t27Oo8FRo4cyc6dO4HMDojPYuzXrx9yuZytW7e+8nELikaj
4drjJG4+SUaRoeJYUGbnJkOpAV0rZLagpCnVHA2MI0Ol5lJIIncinr9il7VeQUhOUzHr4CPW9fNj
66dl+LZ5Mabt198vJD913xeKJ4EkBl1ErUwn7uZR1MrMZmGH6u0xMM5sjYu7eRR1RirJIQEkBl0i
60SsWesVhOCN0yjW7TvKfLUVv3HrCN40A1Wa/kF58lP3XZT1baMlS5ZgZGRE9+7d2bhxI//99592
1k8nJydGjBjB1KlTGT16NOPHj6dp06Yv3LezszNjx47l6tWrLFy4kMDAQM6cOfPKsQ4fPpxWrVrR
r18/li5dyqZNm7Q3RX/99RezZs3S1u3Zsyf169enQ4cOnD17lr1794oZTF+TaCHIxt7eXufil5WJ
iQk//PADP/zwQ44yc3Nzpk+fTkZGBocPH2blypX4+2f2zv7rr79y1Hd1dWXx4sV6j/OispcxMDCg
adOmL/0iv4ydnR0rVqzQW5a1xcHGxiZHv4p3wcA1t7nxJAUXS0NM5AbciVRwYUwlktNVDFt/h4Cv
qhKvUDJk3R3KuGReaG6Fp/BZbVeG1iqiU0+fI/fiSFflnDlcZgANSuR8XfXy4yRcLA21x2rjZ8+Y
LYGkpKswNZS+ct33waMts3lyaCmmrqXQqNWkhARQYfoJDCxsCfxnDKXHb0BqX5R7i77AzL0MqrQU
0mMfY1GiKiU+nQegUy+7xKCLKBOj9R7bslRtpEa6rQrK5DiSH93EvmpbAMzcyyC3ciQ5+DqWJaq8
ct130d27d7lx44b2saCdnV2ud/1///03gM5bB/lRoUKFXN9CyiupVMr06dOZPn16jrLsrQ2i83LB
EwlBAdm3bx8jR45ELpfj7e3Nli1bMDcXr9MVhiP34ngYk8rREeUxkhmw5HQYdyL139ElpKqY0sKT
Uk6mXA9LZuj6OwytVeSlx1h/OZKENGWO9cYyA70JQVRSBg7mz/sBGMsNsDSWEp6YjqedySvXfdel
xz4h7MA/lJ96CEMrRxLunOHGTx1yrW9fowMO1TugSk3m/OgKqNJSkBq9eIS92Mv7SH50Q2+ZmUfZ
HAlBRkIUMlNLDOTPO8nKLe3JiM/Zopafuu+ifv360bhxY6pUefeTF6HwiYSggLRr14527doVdhgC
cCsihVqeVhjJMp+INfKx4bcTj/XWtTOTUcop84LjaWtMTHKG3nrZdS7vkGsLgT6mhlJSMtQ66xQZ
aiyMcn4F81P3Xad4cg9Tt1IYWmU+frH0qYbUOPdE2apkTQCkxmbIrRxQJsa8NCGwKd8Ei+L6nx1L
TXL2ZTEwMs3R5K9OUyA1tnituu+iEydOFHYIwnvk/TvDCMJLWJvIOP/o+Zz2TxJz739hkK2jZs5L
vH75bSHwtjfmTkQKigwVJnIpAeHJmBpKsTPL+RXMT913nczMmoy456+gKlPiUaW9YDjkbK+uafLw
P5LfFgJDaycM5EYkhwRg5uaLKl2BIuwuJs45e6fnp64gvO/evzPMe+jBgwecOHGCnj17Fki9/FAo
FKxbt46YmBhatWqlfd84u8TERH799VeddcOGDcv3yIPvgiYlbZiy9yFzDz/Cw9aYJWeeUNBjmC3o
lL/hfD3tTKhU1ILPNtylVWk7Fp8Oo28VJ+2bI0fuxVHe1RwrE9lL675PTN1KY2BoQuCy8Vj51iLq
9CYkUhkF+R/i3iF/PdklBlKc6vUkcMloXJp8SvT5nViWrIGRfeZz9sSgixhaOWFk5/rSuh+SjRs3
4ufnp33l73Xr5cetW7fYtWsX9vb2dOnSJdfXHY8cOcKxY8e0yx4eHjpjtgivR7xl8BaoVKocA/28
Tr280mg0NGzYkMWLFxMQEECVKlW4dOmS3rrx8fHMnDmT1NRU7b+svbzfJ7amcjb08+NxfDpnHyby
aXUXHJ8+k5dLJdpXCY1kBtTxev4qn9TgeVnWegXlj84+FLczYXdADG3L2DOq3vMOcusvRxKZ5XHF
i+q+TyQGBviOXo3UyIS464dxatAPA7kRMlNrACx9a2tfJbQqXUfnWb1VqVrasqz1CkLR9hOwq9Ka
mIu7MSlSAu+nnRchs8Uh5fHtPNX9kGRkZGjHVCmIenl15swZqlatyq1bt1i0aBHNmzfPte6+ffvY
v3+/9hz1srevhPwRLQQF6NGjR2zfvh1nZ2f8/Py4evUqnTt3RiqVaif7uHfvHhcuXMDf358DBw7g
4+NDs2bNAHTqFYT9+/cTGRnJrVu3kMlkeHp6MnPmTFavXq23vqWlJVOnTi2w4xemxDQVTUvZEqdQ
8seJx7QqnfkKqKmhlD86Z7aSWJnImN/x+Z2+sdxAW5a1XkGxNpExqamH3rLsLQ4vqvu+USbFYOVb
G1W6gicH/8Harx6Sp48GvPvP0dYrMWi+znbF+87U/py1XkEwkMlxbaG/N332FocX1X0fHThwgJs3
b9KgQQNu3LhBlSpV8PLyQi6Xa19PXLt2LRUqVODmzZs8evSINm3aaIcUzlqvIMycOZOJEyfyv//9
D6VSSalSpThy5Aj16tXTW79x48ZiQqM3RCQEBeTBgwdUqVKF5s2bI5VKmThxIqVKlaJz587cu3eP
f/75h549e3Lr1i3GjRtHiRIlKFeuHLNmzeL777+nf//+OvWyi4+PZ/78+XqOnHuz2blz52jUqJF2
BMZmzZppXy3SR6FQ8Ouvv2Jubk7Lli1zjMj4Ptl7K4bbkSlYGsnoU9mJ7hULbkwBIX8S7p4h9sp+
pIYmWHpXwbnxp4Ud0kdr5syZ/Pbbb7Rv3561a9fy8OFDFi1ahJeXF6tXr6Zbt26UKlWKFStWMHXq
VKpUqYJKpWLq1KncvXsXS0tLnXrZHTp0KNeOjB06dKB06dI51p87d057gZfJZDRs2JBz587lmhBc
vHiROXPm4OPjQ6tWrXKdgVXIP5EQFJA///yTvn37Mnv2bAAmTpzIzZs39dY1MjJi7969SKVSatSo
wZo1a+jfv/8L96/RaHKdjyC3ZrPo6GidKZxtbGyIjIzUW9fS0pJhw4YRHh7O8ePHGT16NAcOHKBy
5covjOtd9aHcXX8InOv3wbn+y4efFd686dOnc+7cOby9vUlNTcXLyyvXur169dK++9+oUSPOnDlD
kyZNXrj/jIyMXM9TuT1myM956tmoio8fP2bp0qXMnTuXffv2FWiLxcdMJAQF5OHDh7Rq1Uq7XLFi
xVwTgpIlS2r/gB0cHHKdIjQriUSSa0cbQ0NDvettbW159OiRdjkuLi7XkbyyPy6YPHky8+bNY/ny
5S+NTRCEd198fDwZGRl4e3sDYGxsrPeO/Rk/Pz/tz3k9T8nl8lzPU7ldtG1tbYmLi9Mux8XFaWPM
7tkERpA5GV2JEiU4c+YMNWvWfGlswsuJtpYCUrRoUa5fv65dvnr1aoHu/1kLgb5/ubUQVKpUiUOH
Dmkz8/3791OpUqU8HU8mk723nQrfJEW6ii833SvsMISnglZ8RUYuoxQKuqysrJBKpdqRRTMyMrh1
61aBHuNZC4G+f7m1EFSqVIn9+/cDma0Ihw8fztN5SiKRYGBgIM5TBUi0EBSQwYMHU61aNWJjY5FI
JBw8eFA7dHFBsLa2zneHv6ZNm2JmZkazZs0oXbo0y5YtY9++fcDzPgmTJk1CIpFw+vRp9u/fj0aj
4c6dO2zdupW9e/cWWPwfinSVhr23Ywo7DAKjFPx7IZyEVBX1vK35xO/9ez20IMRdO0iRFsORWxTu
508MukTkqQ1kxEcit7DDq3fOoXffBWPGjKFp06ba8f/VanWBNre/yrDpY8eOpUWLFgQHB3Pz5k1s
bGxo2LAhkNknISUlRdv6+vvvvxMTE4NCoWD37t24u7tTrVq1Aov/YydaCAqIt7c3Z8+excfHh7p1
69K/f3+KFs18VczT05NevXoBUKJECbp166bdzsPDQ1uWtV5BMDAw4MiRI3Tq1AlnZ2eOHz9O1aqZ
Y/M/a3F4ll2rVCpSU1PJyMigVq1aBAQEUL169QKLRSg4t8JTGLr+DvZmcsq4mPHt7gcsOR1W2GF9
tOJvHiPg5+7Ize2wr9Iam/Ivfs5emCZPnszPP/+MnZ0dP/30E+bm5trzVKdOnfD19QWgW7du2tlN
IbND4LOyrPUKQu3atTl+/DjOzs507tyZAwcOaMsyMjJ0XsVOS0vTTjP/9ddfc+jQIW2naeH1id9k
AVq/fj1KpZLDhw+zYcMG7eQbxYsX187RXbJkSZ15wz09PfH09MxRr6BYWFgwdOjQHOuztzjUqlWL
WrVqFeix36R1lyM4eT+B5HQVXnYmfNU4c476QWsz3x+3MpZRz9ua1k/vnOMVSqbufUj7svZsux6N
lbGUL+q6cTQojv8CYijlaMrgGkWQSSXaup3LO7DpahTWJjKG1y6CpXHOr0ucQsk/Z57wICaV4vbG
9K/qjMXTernF+LqKWBmyc5A/hk/HSZYZSNh9K4YB1QvnrZC4G0eJPrcdZUo8Epkcn8G/AfBg3RTS
ooKRGpli7lkBx7o9MZBlvlYbuHQcjrW7EH1+J2plOq4tPyM9LpzwI6uQm9vi2moEMlNLbV2nej2J
OrMZjVqDS5OBGDvk7DSqVmYQfmQFyQ+uIrdyxLlhX4xsXV8YY0F4uOFHPLpMxqlujwLb55ty9epV
Ll++THp6OmPHjqVo0aLatwWy3qhkvzHp0qWL9ues9QpKuXLlKFeuXI712VsbRo0aVeDHFp4TCUEB
SktLQ6lUUqZMGSZMmFDgF3ch095bMfx1MozBNV0wlUuxMX3+Z9y2TGanyaQ0Fb8dC0UCfOJnR5pS
zYYrkcSkZNDc1451lyPo8M8NfBxMqFvcmsWnwzCWGTCguou2blhCOq3L2HHkXhx9Vt1iy8AyOnEo
MlR0XXaTFr621Pe24mxwIgPX3GZdP78Xxpjd6C33SEzL+XzVWGagM07CM9kTk8uhSfi7FNzUwPmR
GhnMvb9H4tZmJHJzWzB43vxsXaYeqpQE1BlpRJ/bRnpcuPYd/9gr+1CE3cWxTncSbp8i4OceGNkV
xa5qG2Iu7OLB2u+1Yw/EXtlHcshNnOr1QhF2j+vT21Phx6NITXTnRLjzx2CMHdyx8qtHavh9bs7q
Qtnv9pGREJVrjNk92jaXlBD9nYE9e/6onZPhGXVGKsnB1zGyd+PektHITC1xqt/7nR3a+FlLoFwu
Z8iQIXTu3LmwQxLeISIhKEDffvttYYfwUUhKV2FpLMXT1oRyRcy0d8oAtqYydt6MJipZidQAjgXF
a5+vSyTwWycfjOUGFLU24vONd5k3xB+JRILMAPbfiWUAmXfZSrWG+R29sTGV06mcA9V/ucjdyBQc
zZ+/0bH3diwxKRnceJLMjSfJAJx5mEhSmuqFMWbX3NeWdKW+iZJePr7vmosR3AxPZkMLv5fWfRPU
6QoM5EYY23tgUbySzkXa0NqZiGuHSY8NQ52RRnzAMeD5oD+ePaZi5lEG20otOfd5KfwmbEJuYYe5
Z3nu/D5Y5zgenb/GqmQNABSP7xB7dT/21dppyxVP7pFw6yQSqYy0mMyJrJQp8SQHX0dmapVrjNlZ
laqJaRH9w1Lrm5QpIzEGJAaE7lyAQ42OpDy+w7Uf21B+6mEMrRxe9ut76wpiimLhwyUSAuG908bP
nvCEdL7bfZ8HMakMqObCmAZFuRKaxOcb7zK0ZhGqehhy9mECCanP77wtjWUYyzMvzCZyAxzM5dr5
AUzkUhRZZhg0M5RiY5rZvC01kOBiaUhMilInIYhIzKCYrbG2VQIyWyjkUkmuMeqzOyAm1xaC5r62
uf4eVpwLZ+2lCP7tXRoTw8J5D9vUtSRF248j9L/fSH54DZtyjSne/2fUacncnNUZp/p9sa3QjPS4
J0QcX6ezrdw6825bamgCBlJtx0ADQxPU6bozDD5r+gcwsnMjI0m3Y2d6XAQyc1vsq7bVrrOv2hZj
R08MrRz0xvjs8UVW8bdO5tpCYFGiao6ZF+WWDqBR497xKyy8Mi+0SUGXSLh9UicWQXgfiITgPXDy
5EkWLlzIsmXLCjuUd4JMKmFYbVeG1XYlKimDyj9fYHitItx4kkwtTysG1ywCwL5bsbzqfECJaSou
hSRSwc2C8MR07kUq8LLTfb+6jIspC08+ppanpTZ5yEpfjPou3K/SQrDoVBhbr0exqrcvViaF+zV2
qN4Bh+odUGekcuW7piQ/uIxEZojMwp6ibUcDEPrf7691jPibRzGu1wu1Mp2EO6exq9xKp9y0iA/K
pBhMnL0xdcs5gp6+GC28q+Sol98WAgOZHAvvqqRHh4BXBdTKdNLjw5GZWunZw4dtxIgRtGrV6oVz
EQjvNpEQvAdSUlIIDQ0t1BhUKhV//PEH//77LwYGBvTu3ZshQ4YUSizbrkex/UY0aOB+TCq1Pa0w
MZRS28uKH/c9pOuym8SkZCA3kFDc/tUmxLEwkvLt7gdYGEm5HpbCgGouOJgbEq94PuVxjWJWtCpt
R935l6ngZo6RzAAnc0OmtvLMNUZ9mpbMvRVAn3PBiXy3+wF1vKwYuy0QgGI2xoUyOmPS/cuE/pfZ
QS8jIQo0GkxcSyGRytAo07n24ydIpIZolK83CU3UmS1En99BatQjTIuUxMq3tk653NIejy6Tuf5T
R8yLldU+FigxaD4pIbf0xqiPpU/+X2Fz7zCB2wsGEH58DakRDzB1KYFV6br53s/7LiwsjKSkpMIO
g0OHDjFjxgzu37+PWq3m3LlzOiMhCrkTCYGQJ4sWLeLu3bvMmTOH2NhYBgwYgL29PR07dnzrsZRy
NMVAIsFAAkWsjCjvmnnyd7cx5sjnFbgalkQxW2OMZQZEJGW+smRlImNWm+cdvTxsjZnU5PkFtLyr
Ofbmz+/yjeUGrO1bmkshSdiYyvB1yuy0Z2powK/tn4+i9n2LYgys7sydSAWpGWrMDA1eGGNBKGZr
xMIuuhMvWRdSK4GhtfPTpnEJMgtbLIpX1jbFl/12D4l3zyK3sMfI0YOkoOczbRbvN+v5XbSBFJ+h
f2rL5Bb2eGZ7j9970HzSYx6DRo251/NBazx7T0dukfnIxqleT2zKNyXl0U1UqYkASKTyF8ZYECx9
qlH+x6MkBV1EbuWEebGyBbZvIX8uXbpE+/btmTlzJnXr1kUmk2Fl9fG11rwqkRDkUXh4OKNHj+by
5cukpaXRu3dvvv32W65fv067du2QSCQ4OjrSr18/Bg0aBGRmqsuXL8fBwYH9+/fj7+/PTz/9xKRJ
kzh37hxNmzZl1qxZSCQSDh06xMqVK3FycmLv3r34+fkxd+5cbG1z3j3u2rWLX375hYiICGrWrMmP
P/6IjY1NrjEWhE8//VTnfd/27dtz9erVQkkIfBxN8XE01Vtmby6nYYnndwNFrDKn0zWSGdCk5PP1
1iYyameZ+tjZ0hBnS90hoE3kUmp66p5M5FIDmpbS/T9xtzHG3Ub3ccKLYnxdDuaG78xARIY2zthV
/kRvmdTIFOsy9bXL1n7P75ptyj1/V18ikWBXqWWW7Uyw8W+osy+JgRSL4jlHr8tez9DKAUMr3Ulx
XhRjQZFb2Ol8psKybds2Zs+eTVhYGBqNhv/++48SJUowceJE1q1bh6GhIb6+vvz444/a1w0HDx5M
mTJlOHDgAMHBwYwdOxY3NzcmT55MWloa06ZN0w4UNHjwYCpVqsTOnTt58uQJAwcO1NtSqFAomDJl
Cvv27cPY2JghQ4ZoX2XMLcaCMH36dEaMGMHgwYNfXlnIQSQEefTsorthwwbkcjnW1tZA5kBDu3fv
BjKbzD7//HPKlStH1apVSU5OZuXKlfz+++/06NGDzz//nOrVq/PTTz8xbNgw+vTpQ4MGDWjVqhXJ
ycksXbqUWbNmsWjRIubOncvgwYPZsGGDThynTp3ixx9/ZPr06dja2rJkyRK+/PJLli9fnmuM2YWG
huY6k1i1atVYtWpVjvVZk4GkpCT27dv3wc5zkL01QShcOq0JQq6USiX9+/fn33//xcvLC4lEgrt7
5tgXo0aNYsCAASiVSo4fP07Pnj25cOECkDlR0Llz51iwYAFRUVH06tWLBg0aMHv2bK5du0bfvn21
c6I8fvyYI0eOsHDhQjIyMhgwYADFixfXzi/wzLBhwyhWrBhLliwhNjaWzz77DC8vL6pWrZprjNnN
nj2bP//8U2/Zr7/+qjN3zDOXL1+mevXq1K5dG6VSSc+ePRkxYsQr/04/NiIhyCN7e3sOHjyonVL4
2SRBGo2GhQsXcvjwYeLi4oiKiuLixYvaEQFr1qypbTHo2rUrp0+fpmvXrgC0bt2aGzduaP+wy5cv
z+jRmZ2wfv/9dxwcHFCr1TpxrFq1irt37zJgwAAg8yTwbOjR3GLMzsnJSZvEZGdi8uJn7gqFgg4d
OjB48OAPdkKR7K0JQuF6F+683wdSqRRzc3MOHTqEgYEBdevW1U589ujRI6ZMmcKdO3dIS0vj4cOH
qFQq7blj/Pjx2oHJ3N3dGTduHFWqVKFKlSqMGjWKhIQELC0zB4oaO3asdtbBkSNHsmXLFp2EQKVS
sWbNGtzc3Fi5ciWQOaPhiRMnqFGjRq4xZte/f3/atWunt8zZ2Vnv+uTkZNatW8fcuXNJSkqif//+
uLq60qFDh/z9Mj9SIiHIo0mTJuHl5cXOnTsZP348w4cP1w4DevPmTebPn4+dnR3fffedzvSfFhYW
2p/lcnmO5awTE2UtMzU1RaPR6AzbCZCYmMiQIUPo27evdt2zu/fcYswuPDw8157AubUQQGbLQOvW
rWnWrBnjx4/XW+ddk65UI5FkNvULhUujUqJRqzCQGxV2KB8kiUTC8ePH+eeff/jxxx/p16+f9vFj
u3bt+Oqrr5gyZQpyuZwyZcqQkZGhTQhe9TxlaWmJQqH7iuizAdq2bNmiM/OhnZ3dC2PM7p9//sl3
C4GrqyuDBg2iRo3MMSt69erFsWPHREKQR+IsmUdSqZRevXqxevVq1q5dy9q1a4HM5vfKlStTvXp1
TExMOHr06Csf4/Tp01y7dg2AJUuW4Ofnh5GR7smzYcOGbN68GXNzc7y9vfH29qZYsWIvjDG7Zy0E
+v7NnDlT7zYJCQk0a9aMli1b8r///e+VP+PbNnXfQ5aeDS/sMEhTqklOU5Gm1G3xUalffaY2lVqT
Y6a39KfHUWTon1muMEWe2kjQ8gkvr/iGqZUZqFKTUWUb60Cj0aBRv/rvTa1MR5WajEaV+SaKRqXM
PE5aymvFmx9FixZl8uTJHD58mLp163Lw4EFUKhWRkZG0adOGMmXKcOjQIZRK5ct3lotly5aRnp6O
QqFgxYoVOeY8MTU1pUqVKqxduxYvLy/teepZT399MerTv3//XM9TuT3ybNeunfYzKxQKjh07JkaM
zQfRQpBHgwcP1v6hJSQkMHfuXAAGDRpE06ZNWbx4MUZGRq816Ue5cuUYMGAAjx49QiKRsG3bthx1
+vTpw40bN/D29sbe3h6ZTMYnn3zCL7/8kmuM2clkslznG8/Nb7/9xtmzZwkPD2fhwoUA9OjRgx9+
+CH/H/QjNHZrIDtvRtO5vCM/tfbi6uMkvt/9gIshSdiZyRnfqChdyju+fEeAUqVh3LZAtlyLQi6V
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
AI_EOF

cat > set4/q1/output.txt <<'AI_EOF'
Accuracy: 0.9375
AI_EOF

cat > set4/q1/salaries.csv <<'AI_EOF'
company,job,degree,salary_more_then_100k
google,sales executive,bachelors,0
google,sales executive,masters,0
google,business manager,bachelors,1
google,business manager,masters,1
google,computer programmer,bachelors,0
google,computer programmer,masters,1
abc pharma,sales executive,masters,0
abc pharma,computer programmer,bachelors,0
abc pharma,business manager,bachelors,0
abc pharma,business manager,masters,1
facebook,sales executive,bachelors,1
facebook,sales executive,masters,1
facebook,business manager,bachelors,1
facebook,business manager,masters,1
facebook,computer programmer,bachelors,1
facebook,computer programmer,masters,1
AI_EOF

cat > set4/q2/code.py <<'AI_EOF'
import heapq

s = tuple(map(int, input("Enter start state row-wise (0 = blank): ").split()))
G = (1, 2, 3, 4, 5, 6, 7, 8, 0)
h = lambda b: sum(abs(i//3-(v-1)//3) + abs(i%3-(v-1)%3) for i, v in enumerate(b) if v)

if sum(x > y for i, x in enumerate(s) if x for y in s[i+1:] if y) % 2:
    print("Not solvable"); exit()

Q, seen = [(h(s), [s])], set()
while Q:
    f, p = heapq.heappop(Q); b = p[-1]
    if b == G: break
    if b in seen: continue
    seen.add(b); i = b.index(0)
    for j in (i-3, i+3, i-1, i+1):
        if 0 <= j < 9 and (j//3 == i//3 or j%3 == i%3):
            n = list(b); n[i], n[j] = n[j], n[i]
            heapq.heappush(Q, (len(p) + h(n), p + [tuple(n)]))

for k, b in enumerate(p):
    print("Step", k); [print(*('_' if v == 0 else v for v in b[r:r+3])) for r in (0, 3, 6)]
print("Solved in", len(p)-1, "moves")
AI_EOF

cat > set4/q2/output.txt <<'AI_EOF'
Enter start state row-wise (0 = blank): 4 1 3 0 2 6 7 5 8
Step 0
4 1 3
_ 2 6
7 5 8
Step 1
_ 1 3
4 2 6
7 5 8
Step 2
1 _ 3
4 2 6
7 5 8
Step 3
1 2 3
4 _ 6
7 5 8
Step 4
1 2 3
4 5 6
7 _ 8
Step 5
1 2 3
4 5 6
7 8 _
Solved in 5 moves
AI_EOF

cat > set5/q1/code.py <<'AI_EOF'
import numpy as np

S = tuple(map(int, (input("Start (9 nums, 0=blank): ") or "1 2 3 4 0 6 7 5 8").split()))
G = tuple(map(int, (input("Goal  (9 nums, 0=blank): ") or "1 2 3 4 5 6 7 8 0").split()))

def nbrs(s):
    i = s.index(0)
    for j in (i+3, i-3, i+1, i-1):
        if 0 <= j < 9 and (abs(i-j) == 3 or i//3 == j//3):
            l = list(s); l[i], l[j] = l[j], l[i]; yield tuple(l)

for limit in range(31):
    q = [[S]]
    while q:
        p = q.pop()
        if p[-1] == G: break
        if len(p) <= limit:
            for x in nbrs(p[-1]):
                if x not in p: q.append(p + [x])
    else:
        print(f"Depth {limit}: goal not found"); continue
    break

print(f"\nIDDFS: goal found at depth {len(p)-1}\n")
for s in p: print(np.array(s).reshape(3, 3), "\n")
AI_EOF

cat > set5/q1/output.txt <<'AI_EOF'
Start (9 nums, 0=blank): 1 2 3 4 0 6 7 5 8
Goal  (9 nums, 0=blank): 1 2 3 4 5 6 7 8 0
Depth 0: goal not found
Depth 1: goal not found

IDDFS: goal found at depth 2

[[1 2 3]
 [4 0 6]
 [7 5 8]] 

[[1 2 3]
 [4 5 6]
 [7 0 8]] 

[[1 2 3]
 [4 5 6]
 [7 8 0]] 

AI_EOF

cat > set5/q2/code.py <<'AI_EOF'
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)

model = MLPClassifier(hidden_layer_sizes=(10, 10), max_iter=1000, random_state=42).fit(Xtr, ytr)

print("Accuracy:", model.score(Xte, yte))
print("Predicted:", model.predict(Xte[:10]))
print("Actual   :", yte[:10])
AI_EOF

cat > set5/q2/output.txt <<'AI_EOF'
Accuracy: 0.9333333333333333
Predicted: [1 0 2 1 1 0 1 2 2 1]
Actual   : [1 0 2 1 1 0 1 2 1 1]
AI_EOF

cat > set6/q1/code.py <<'AI_EOF'
from collections import deque

q, seen = deque([[(0, 0)]]), {(0, 0)}
while q:
    path = q.popleft(); x, y = path[-1]
    if x == 2: break
    p, r = min(x, 3-y), min(y, 4-x)
    for s in [(4, y), (x, 3), (0, y), (x, 0), (x-p, y+p), (x+r, y-r)]:
        if s not in seen: seen.add(s); q.append(path + [s])

print("(4L jug, 3L jug)")
for i, s in enumerate(path): print("Step", i, ":", s)
AI_EOF

cat > set6/q1/output.txt <<'AI_EOF'
(4L jug, 3L jug)
Step 0 : (0, 0)
Step 1 : (4, 0)
Step 2 : (1, 3)
Step 3 : (1, 0)
Step 4 : (0, 1)
Step 5 : (4, 1)
Step 6 : (2, 3)
AI_EOF

cat > set6/q2/code.py <<'AI_EOF'
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
df = pd.read_csv("/content/Iris.csv")
X = df.iloc[:, :4]
y = df["Species"]
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=.2, random_state=42
)
k = int(input("Enter K: "))
m = KNeighborsClassifier(k)
m.fit(Xtr, ytr)
x = [float(input("Enter value: ")) for _ in range(4)]
print("Flower belongs to:", m.predict([x])[0])
AI_EOF

cat > set6/q2/output.txt <<'AI_EOF'
Enter K: 3
Enter value: 3.2
Enter value: 3.6
Enter value: 4.8
Enter value: 5.3
Flower belongs to: Iris-setosa

/usr/local/lib/python3.13/dist-packages/sklearn/utils/validation.py:2739: UserWarning: X does
not have valid feature names, but KNeighborsClassifier was fitted with feature names
  warnings.warn(
AI_EOF

cat > set7/q1/code.py <<'AI_EOF'
import random, itertools
N, P = 8, 100
C = list(itertools.combinations(range(N), 2))
f = lambda b: sum(b[i] != b[j] and abs(i-j) != abs(b[i]-b[j]) for i, j in C)

pop = [[0, 4, 7, 5, 2, 6, 1, 3]] + [random.sample(range(N), N) for _ in range(P-1)]

while max(map(f, pop)) < len(C):
    pop = sorted(pop, key=f, reverse=True)[:P//2]
    for _ in range(P - len(pop)):
        a, b = random.sample(pop, 2); p = random.randint(1, N-1)
        c = a[:p] + b[p:]
        i, j = random.sample(range(N), 2)
        if random.random() < .3: c[i], c[j] = c[j], c[i]
        pop.append(c)

b = max(pop, key=f)
print("Positions:", b, "\n")
for r in b: print(*('Q' if c == r else '.' for c in range(N)))
print("\nFitness score :", f(b))
AI_EOF

cat > set7/q1/output.txt <<'AI_EOF'
Positions: [0, 4, 7, 5, 2, 6, 1, 3]

Q . . . . . . .
. . . . Q . . .
. . . . . . . Q
. . . . . Q . .
. . Q . . . . .
. . . . . . Q .
. Q . . . . . .
. . . Q . . . .

Fitness score : 28
AI_EOF

cat > set7/q2/code.py <<'AI_EOF'
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
df = sns.load_dataset('iris')
X = df[['petal_length', 'petal_width']]
model = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = model.fit_predict(X)
plt.scatter(df['petal_length'], df['petal_width'], c=df['Cluster'])
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.title('K-Means Clustering')
plt.show()
AI_EOF

base64 -d > set7/q2/output.png <<'AI_EOF'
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
DB482LxvxowZSElJMX8/bdo0dOnSpUAf48ePx1tvvYUvv/wSS5YswZgxY6DRaCye79ixY6hUqRJW
rlwJABBCmL88PT3N66qkpKRg8ODBOHbsGHr27ImaNWtCo9EgNTUViqIgMTERNWrUMPfbrFmzfOep
UqUK1Go14uLizNsmTZqEYcOGoU6dOnjssccQHh6Ovn37olq1ajbvkZ+fH7Kzs5GTk2P1ukpTcePM
Y+89ztOiRYsixWfPvT5z5gweeOABeHt722xLVJ4xuSFyUdWqVcOePXvQp08fjBgxAitXrsTw4cMB
ABMnTkRWVpb5WGuDRp988km8/vrrmDRpEq5cuYLx48dbPV9OTg5kWcalS5cK7Bs8eDDq1KkDAJgz
Zw4OHjyIkydP5ltn5d1338Xu3bvzjfEBAF9f33zfS5IElUoFvV5v3jZgwACcP38ev/zyC/bs2YNX
XnkFGRkZeOONN/B///d/VmNu2bIlIiIicOrUqWLPHsp7KqYoSr7t997fksaZx957nKdy5cpFuBL7
7rWiKPmeGuWxtI2ovOK/ZiIXVqVKFURERKBv37544oknsHTpUowePRpz5syxq31wcDAGDBiAZcuW
oVWrVnjooYesHtu0aVOcP38e8+bNs/lBFxkZiYYNGxZYQC4yMtK+i7KiTp06eP311/H6669Dr9fj
hRdewIcffoixY8daXaxu7Nix+Pzzz/HDDz9YTW50Oh2ysrJQqVIli/vz1vm5efNmvu3WVgAuLE5Z
tv6239577Ej169fH9u3bYTAY8sVw8eJFp8RD5Agcc0Pk4oKCgrBr1y60a9cOY8eONY+hsdf06dMx
efLkQp8svPjii8jKysKsWbMK7EtJSUFUVBQA04d7dHR0vtdi+/fvx759+4oU172OHDmS73sPDw/z
dOT7x/Dcq1WrVnjllVewaNEi8xTse924cQMDBgzA1atXrfbRpEkT+Pn54ddffzVvMxqN+WYvFSXO
vJlZiYmJBdrbe48daezYsUhOTjYv5AiYnubcP96HqDzjkxuiciAgIADbt29H//798cwzz0Cv1+Pf
//63XW07dOiADh06FHpcx44dsXjxYkyYMAERERHo0aMHPDw8cOHCBezfvx8LFy5EgwYN8Prrr+OX
X35Bt27dMGLECMTGxiIyMhKvvvoq3n777WJd35dffonIyEiEh4ejZs2aiImJwZIlSzB27Fi0bNnS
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
YXJDREREboXJDREREbkVJjdERETkVpjcEBERkVthckNERERuhckNERERuRUmN0RERORWmNwQERGR
W2FyQ0RERG6FyQ0RERG5FSY3RERE5FaY3BAREZFbYXJDREREboXJDREREbkVJjdERETkVpjcEBER
kVthckNERERuhckNERERuRUmN0RERORWmNwQERGRW2FyQ0RERG6FyQ0RERG5FSY3RERE5FaY3BAR
EZFbYXJDREREboXJDREREbkVJjdERETkVpjcEBERkVthckNERERuRe3sAMi5jIqCuLRUCAGE+ftD
JTPfJSKi8o3JTQWlCIEfI4/hh8hjSMhIBwCEePvg6Vat8VyrtkxyiIio3GJyUwEJIfD6jq3YcP4s
xD3bb2Zm4OP9e3H65k38t98AyJLktBiJiIiKi7+eV0B/XruK9fclNnkEgN+jLuCPy/+UdVhERESl
gslNBbTy9EmobDyVUUkSlv99ouwCIiIiKkVMbiqgqKREGIWl5zYmRiHwT1JSGUZERERUepjcVEB+
HtrCj9EWfgwREZErYnJTAT3WsDFsDRWWJQmPNWxcZvEQERGVJiY3FdDIB5uhirePxXE3KklCoKcX
nmjW3AmRERERlRyTmwrIX+uJVcMfR62ASgAAtSxDnbuuTQ1/f6waNhJBXt5OjJCIiKj4uM5NBVW3
UiB2jH0a+6Ov4a+4GAgBtK8Rhu6163B9GyIiKteY3FRgsiShW+066Fa7jrNDISIiKjV8LUVERERu
hckNERERuRWXeS2lKApkO4o1GgwGGAyGfNtkWYaHh4ejQqvQMvR6JGSkw0+rRRVvH2eHQ0REVCin
P7mZM2cOqlatCo1Gg+bNm2PXrl02j580aRJ8fHxQqVIl81enTp3KKNqK40Z6Gqbt3Io2332DPst+
QofvF+LxtatxMCba2aERERHZ5NTkZuHChfjwww+xYsUKpKSkYOjQoRg4cCCuXLlis92QIUOQnZ1t
/jp27FgZRVwxxKelYcjPK/C/c2ehNxrN24/FX8fYDWux7Z8oJ0ZHRERkm1OTm88++wzPPvss+vTp
A19fX8yaNQvBwcFYuHBhoW0VRSmDCCumuQf+xO3MzAL1pxQhIITAtB3boLvv1SAREZGrcFpyk5iY
iKioKISHh5u3SZKE8PBwHDx40GbbzZs3Q6vVIigoCIMGDUJUFJ8klJaU7GxsjrpotbCmAJCq12Er
n94QEZGLclpyk5CQAACoUqVKvu0hISHmfZY0btwYGzduRHp6Oo4dOwYhBMLDw5GcnGy1jU6nQ2pq
ar4vsiwuLRWGQp6KqWUZV2zcbyIiImdy+oDi+18vKYoCycYKuVOmTEHfvn2h1WpRt25drFixAnfu
3MHPP/9stc2cOXMQEBBg/qpZs2apxe9ufDSFzzpThIAvZ6cREZGLclpyU61aNQDAzZs3822/efMm
QkND7e7H398fYWFh+Oeff6weM2PGDKSkpJi/YmJiihd0BVArIACNKgfbrBouhEC/+g3KLCYiIqKi
cFpyExgYiKZNmyIiIsK8TVEUREREoEuXLuZtBoMBer3eaj9JSUmIjo5GWFiY1WO0Wi38/f3zfZFl
kiTh1Y5dYHnEjalkw7AmDyLMP6BM4yIiIrKXU19LTZs2DT/++CPWrVuH69ev49VXX0V6ejomTpxo
PmbChAlo3bo1ANPYmf79++PPP/9EYmIiIiMjMXz4cAQGBmLMmDHOugy30/eB+pjb5xFoVWpIADSy
DFXuq8LBjZrg/Z59nBsgERGRDU5doXjcuHFIT0/HjBkzkJCQgObNm2PHjh35nsJoNBpotVoApicw
r732Gj744ANERkYiMDAQ3bp1w9KlS1G5cmVnXYZbGtG0GR55oAF+u3ge0Sl34Kf1RP8GDVG3UqCz
QyMiIrJJEsLKnF83lpqaioCAAKSkpPAVFRERUTlh7+e302dLEREREZUmJjdERETkVlymKjhZJ4Qw
L65Xw88fGpWqSO0Px8XgcnIy2tcIQ73AoHz7jIqCuLRUCAGE+ftDdV9l9pJUBTcoCmJTU6CSZNTw
94dsY/0iIiKi0sLkxoUJIbDq9CksOnYEMakpAIBATy+Me6glJrbtAI9CkpwP/ozAkpOR+UopeKs1
+PSRR9G3Xn38GHkMP0QeQ0JGOgAgxNsHT7dqjedatcWtzAx8/td+bLxw3lw8s131GpjSoTM61axl
87w5RiO+PX4Ei09EIjErEwBQw88fz7dui7EtWtpcpJGIiKikOKDYhQcUf/Dnbvx44hgkIN+6MxIk
dK1VC98/NsTqU5zJW3/HpovnrfbdvkYYjsTFFljPRgLQs049nL55A4lZWfkSo7wnL1/3fwyPPGB5
ET+jouCF3zYi4upli2vljGn+EGb36M0Eh4iIiowDisu5kwk38OOJYwBQIEkQENgbfQ3rz5+12DY5
K8tmYgMAhy0kNnnn2nX1crGrgm+6eAG7rCQ2ALD875M4cj3OZmxEREQlweTGRa36+yRUkvW/HhkS
lv990uK+N3ZuLfH5rZXOLKwq+Iq/T9gcW6OSJKw6farE8REREVnD5MZFXUpKglFYr86tQFitzP1P
UpKjwgJguyr45eQkKDbedBqFwKWkREeFRkRExOTGVflrtYXOLvL10Fjc7q2xvL202KoK7lNItXAJ
pmsjIiJyFCY3LmpAw0Y2n4CoJAmDGjWxuO+1Tl0dFRYA21XBBzVsYjMpEwAGNmzsoMiIiIiY3Lis
AQ0aonZAJXPBynvJkgQvjQbjHmplsW2PuvUKfTriIass9q2SJPjZePpSWFXwsS1awtfDw2rfYX7+
GGwlKSMiIioNTG5clKdag5VDR6JR5WAAgFqSoc5dYC/E2wcrho5EDT/r0+D2jHsWvlZeT7UIqYot
Y55CrYBKpr7lu33X8PfHupGji10VvKqvL1YNHYmqvr4F+n4gqDJWDhvp8NdmRERUsXGdGxde5wYw
vQI6cj0Oe6OvwqAoaBVaDb3qPmBOGAqz8cJZ/Pevg0jP0SPUxxdz+zyCJlVCAJjGzuyPvoa/4mIg
hGntm+6165hfK6XqdMWuCm5UFOy+egVH4+OgkmR0rlkLncJqcn0bIiIqNns/v5ncuHhyQ0RERCZc
xI+IiIgqJCY3RERE5FZYOLMcUBQFx+KvQ280olVoNXjfN5vpemoK9sVcQ1VfP4TXrlug/e3MTKTq
shHi42t1fRprSlIVnIiIyBmY3LgwRVHw6vYt+D3qgrnOkwTTwN/vHhuCqMRbeObX9UjR6cxtJACP
NWqM+Y8MwJHrsfj84AH8FRcDwDRz6bGGjfFqpy42Z1oBwI30tGJXBSciInImDih24QHFj61ahjO3
blrc56vxQHqO3mrb+oGVcfmOqQzDvYsBqiQJlTy9sOHxJ1HDyrXHp6Vh6JoVBYpn2lMVnIiIyFE4
oLicW3v2jNXEBoDNxAYALiUnQhGiwCrHRiFwJzsL/7d3t9W2cw/8Weyq4ERERM7G5MZFLTj6l8P6
NgqB7Zcv4XZmZoF9KdnZ2Bx1sUBik6ewquBERETOxuTGRd3MyHBo/4oQiE1NKbA9Li0VBsV6NXLA
dlVwIiIiZ2Ny46K0KseP9bY0c8pHU/hsKltVwYmIiJyNyY2L6vtAfYf1LQGoVykQDwQGFdhXKyAA
jSoHw1aRBFtVwYmIiJyNyY2Lmtalm931oyyRcr8sEQBe7dTFYp0nSZLwascusDaFrrCq4ERERM7G
5MZFVfL0wi/Dn4BWpSqwT5YkfPrwo+hdt57Fth6yjJ1jn8aIps0g5R6vkWVIADxUKnzQsw/6N2hk
9dx9H6hf7KrgREREzsZ1blx4nRvAtJDfslMn8FvUBRgVBR3DauKVDp3hqTaNyYlJScF/dmzBtTvJ
0KrUeKZVa4xv2cbcPjrlDn67eAEpumzU9A/AoEaN4a/1tOvcJakKTkREVNpYFdyG8pTcEBERkQkX
8SMiIqIKickNERERuRUWziwlQghcT0+D3mhEdV8/aNVFu7WXkxMRk5KKB4KCCsxEMhgMWHn6b2Qb
cjC0SVME+/jm27/78j/4/sRR1K0UhPd79S3Q9zeHDyLyxg0Ma/og+tVvmG9fSmYmvjtxDIoi8ELr
tgjw9s63vyRVwQ2KgtjUFKgkGTX8/c21qYiIiByJY25KYczNhvPn8M2Rv3Ap2VSo0s9Di9HNW+Dl
9p3grdHYbLv+/Fn835+7kZSdZd5WzdcXH/V5BJ2qh6Hnsh8Rl5aWr42fhxY7xozHz6dP4fPDBwv0
6efhgZMTXkavJT/gasqdAvtHN2+ON7v2RIfvvkHGfTWivNRqHBj/PLIUY7GrgucYjfj2+BEsPhGJ
xCxTiYcafv54vnVbjG3R0uIUdCIiosJwQLENpZncfH3kL3x6cD8kIN/aMLIkoUVIVawcNhKeassJ
zpKTkZi9Z5fVvjWyjJxCSiE4SpBWixS9vshVwY2Kghd+24iIq5ctrpUzpvlDmN2jNxMcIiIqMg4o
LgNX7iTj04P7AaDAB7kiBE4mJGDZqRMW2xoUBR/8GWGzf2clNgCQpNMVqyr4posXsMtKYgMAy/8+
iSPX40o5WiIioruY3JTAz2f+Ni9uZ4mAwLKTJyzuW3oy0mrlbVdWWFXwFX+fsDm2RiVJWHX6lIOi
IyIiYnJTIleTkwtNUGLTUqFYOObvmwmOCsvhbFUFv5ycZPF68xiFwKWkREeFRkRExOSmJHw8PGw+
uQEAT7Xa4pMMf63WUWE5nK2q4D6FVAuXUL6vnYiIXB+TmxLoX7+hzSc3KknCQCs1nJ5v3dZRYTmc
rarggxo2sflaSgAY2LCxgyIjIiJiclMiPerUxYNVQiw+vZElCWpZxvOt21lsG+YfgDbVqjs6xFJX
WFXwsS1awtfKEy2VJCHMzx+DGzVxdJhERFSBMbkpAZUsY/HgYWiVm6SoJBlq2XRLK2k9sXjwMDSo
XNlq+1XDHkezKiEW9/WoXQdzez9ite2oZi3MxTMteb97T6v7NLKM51q1trr/yWYPFbsqeFVfX6wa
OhJVfU0LDarlu/fkgaDKWDlsZKFr/xAREZUE17kphUX8hBA4lXADu65ehs5oRLMqIXj4gQbwUKns
ah8Zfx1fHf4LiVmZqObnj/907IL6uUmRwWDAK1s3Y2/MVQgBNAyujB8HDUMlT1Nl7x2XovDilk3m
12OtqoZi3eNPmvuesu03/HbhIhQIqGUZH/bsg+EPNgcAZObk4PG1q3Eh8TYA4IHAIKwbOdqcfJSk
KrhRUbD76hUcjY+DSpLRuWYtdAqryfVtiIio2LiInw2sCk5ERFT+cBE/IiIiqpCY3BAREZFbYXJT
RnQGAy4nJ+F6WipK+01gUmYm/rx2BaetLAx4MfE29ly9goT09FI9LxERkSuyPt2GSkWaTocvDh/E
6tOnkJGTAwBoVDkYk9p1xICGltfAsdfl5ERM/H0Tou5Z8ddLrca/27TD5A6dsexUJD49sB+pep15
f03/AHz+SH+0LofT0ImIiOzBAcUOHFCcoddjZO5spHtLEuRVEH+zazieK+ZifleSk/HIisUwWCmu
2SS4Cs7dvmVxnwRgzfAn0KZ6jWKdm4iIyBk4oNgF/BB5rEBiA9ytIP7R/j9xPS21WH1P2rLJamID
wGpik3f+SVs2Feu8REREro7JjYMIIbD87xM2i0gCwC9nTxe57zRdts3kxR4JGRm4mLu+DRERkTth
cuMgWQYDbmdmFnrclTuWq2vbcikpqTghFXDiRnyp9ENERORKmNw4iIdKVWjFcFmS4OtR9ArZwd7e
xQ3LIf0QERG5EiY3DqKWZfSr38BmgmNQFPSv37DIfdcMqAT/YiRF99LIMnrUrluiPoiIiFwRkxsH
mtCmPSRJgqX0RiVJaB1aHZ3Cahar78kdOtncL1s8611jW7SELPOvn4iI3A8/3RzowZCq+GHQEPhr
TUUu762u3b5GGH4YNKTYhSSfbtUGz7VqY3FfFW9vRDz1DOpWqmRx/6CGjTHTRtVwIiKi8ozr3JRB
4UydwYAtl6JwPvEWtCoV+tSrj+YhVUul79uZmfj4wF5cvH0L3hoPjG/ZCg8/0MC8/6/YaCw4ehgp
2dmoFVAJb3TphjD/gFI5NxERUVliVXAbWBWciIio/OEifkRERFQhMbkhIiIit+IyyY1io5RAabYh
IiIi9+b05GbOnDmoWrUqNBoNmjdvjl27djmkDREREVUMTk1uFi5ciA8//BArVqxASkoKhg4dioED
B+LKlSul2oaIiIgqDqfOlmrYsCH69++P+fPnAzAVm6xduzZGjRqFuXPnllqb+3G2FBERUfnj8rOl
EhMTERUVhfDwcPM2SZIQHh6OgwcPllobIiIiqlicltwkJCQAAKpUqZJve0hIiHlfabQBAJ1Oh9TU
1HxfRERE5J6cPqD4/hlPiqIUWpKgqG3mzJmDgIAA81fNmsWr50RERESuT+2sE1erVg0AcPPmzXzb
b968idDQ0FJrAwAzZszAq6++av4+JSUFtWrV4hMcIiKiciTvc7uw4cJOS24CAwPRtGlTREREYPjw
4QBMT2AiIiLw9NNPm48zGAxQFAUeHh52t7mfVquFVqs1f593c/gEh4iIqPxJS0tDQID1OolOS24A
YNq0aXjhhRfQq1cvdOrUCR9//DHS09MxceJE8zETJkzAX3/9hdOnT9vdpjDVq1dHTEwM/Pz8il2V
25LU1FTUrFkTMTExnIVlJ96zouH9Khrer6LjPSsa3q+iK8k9E0IgLS0N1atXt3mcU5ObcePGIT09
HTNmzEBCQgKaN2+OHTt2ICwszHyMRqPJ99TFnjaFkWW5SMcXlb+/P/+RFxHvWdHwfhUN71fR8Z4V
De9X0RX3ntl6YpOnQlYFdxSun1N0vGdFw/tVNLxfRcd7VjS8X0VXFvfM6bOliIiIiEoTk5tSpNVq
8e677+Z7jUa28Z4VDe9X0fB+FR3vWdHwfhVdWdwzvpYiIiIit8InN0RERORWmNwQERGRW2FyQ0RE
RG7FqevcuJsLFy7g1q1b6Nq1q7NDKReuXLmCzMxM1KtXD15eXs4Ox+XpdDqcP38efn5+qFOnDmSZ
v5vYIz09HSdOnEBoaCjq16/v7HBckk6nw5EjRwpsf/DBBxEYGOiEiMoPvV6Ps2fPIjg42KHrp5V3
UVFRFgtcq9VqdOzYsdTPx+SmFKxbtw6fffYZzp07h+TkZOTk5ECt5q21ZsWKFZg1axYMBgO8vb0R
GxuL999/H6+88oqzQ3NJOp0OM2fOxE8//YRatWohPj4ePj4+WLx4MRNpOzz77LNYu3Ytnn76aXz/
/ffODsclxcfHo1u3bmjTpg08PT3N2z/++GN07tzZiZG5tm+//RbTpk1DaGgohBBo0aIFFi9eDG9v
b2eH5nJ++eUXbN68Od+2U6dOITQ0FBcvXiz18/ETuBScPXsWc+fORWxsLEaNGuXscFxebGwstm3b
hnr16gEA1q9fj6FDh+Khhx5CeHi4k6NzPWlpaahXrx7i4uKg1WphNBrx3HPP4YknnkBsbKyzw3Np
3377LeLj49GhQwdnh1IurF69mk+37PTzzz/jpZdewoYNGzBgwAAApp9lKSkpTG4sePPNN/Hmm2+a
v09JSUG1atUwfvx4h5yPz7VLwdtvv83foItg2rRp5sQGAIYMGYLQ0FDs37/fiVG5ruDgYEycONG8
JoRKpUL37t1x8+ZNGAwGJ0fnus6cOYNZs2Zh2bJlfIVnp6tXryIyMhJpaWnODsXlvf322xg3bpw5
sQFMP8uqVavmxKjKj1WrViEnJ8dhyQ2f3JDTXbt2Dbdu3eJvjIW4cOECEhIScPXqVbz//vuYNWsW
X39akZWVhccffxzz5s1D7dq1nR1OuTFu3DgEBgYiKioK48aNwxdffMGnEBbExMQgKioKH3/8MZKS
knDlyhXUqlULVapUcXZo5cYPP/yAAQMGFFoAs7j4k5GcKi9zb9q0Kf71r385OxyXtmrVKmzbtg3/
/PMP6tevz/tlw5QpU9CyZUuMHj3a2aGUC15eXli/fr3539SZM2fQs2dP+Pj44L///a9zg3NB169f
BwD88ccfmDBhAqpXr47z58/jsccew5IlS/KNW6KCTp06haNHj2LWrFkOOwef1ZLTGI1GjB07Fpcu
XcLGjRvh4eHh7JBc2qxZs3Dw4EFcv34drVu3Ro8ePfj6wIJdu3ZhxYoVGDVqFPbt24d9+/YhNTUV
CQkJ2LdvH4xGo7NDdDlVq1bNlyw/+OCDeOWVV7B69WrnBeXCNBoNAOCvv/5CVFQUjh8/jvPnzyMi
IgL/93//5+ToXN8PP/yAsLAw9OvXz2Hn4JMbcgqj0Yhx48Zh37592L17N+rWrevskMoNtVqNqVOn
4uuvv8axY8fQo0cPZ4fkUnQ6HVq2bIk5c+aYt127dg03b97E9OnTsXXrVvj6+joxwvKhatWq5nFd
fP2ZX96rztGjR8PPzw8AUKtWLTz66KPYu3evM0NzeTqdDsuXL8ekSZOgUqkcdh7+i6UypygKxo8f
jz179iAiIoJjbQqRkZEBHx+ffNsuXboEAKhcubIzQnJpjz76KB599NF827p27YrGjRtzKrgVlv6N
bd++HY0aNWJiY0HlypXRtm1bxMXF5dseGxvLcTeFWL9+Pe7cuYNnnnnGoefhv9pScOnSJdy4cQMX
LlwAAOzfvx8qlQrNmzdHQECAk6NzPRMmTMCaNWuwaNEiJCQkmBd2ql69er5ZVGSydu1abNiwAUOH
DkVoaCjOnj2Ljz76CMOGDUPz5s2dHR65gY8//hjR0dHo168ffHx8sG7dOmzcuBG//PKLs0NzWXPn
zsXgwYMRGhqKFi1aYNu2bfjzzz/x559/Ojs0l/bDDz/g4YcfdvhAf1YFLwVz587Fpk2bCmyfP38+
2rZt64SIXNvQoUNx8+bNAtuHDRuGqVOnOiEi1/fHH39gxYoViI2NRbVq1fDYY49h6NChnOJspxdf
fBG1a9fGtGnTnB2KSxJCYM2aNdi4cSPu3LmDhg0bYuLEiWjUqJGzQ3NpBw4cwDfffIOEhATUq1cP
kyZN4i8cNqSkpOCxxx7Dm2++6dDxNgCTGyIiInIz/LWPiIiI3AqTGyIiInIrTG6IiIjIrTC5ISIi
IrfC5IaIiIjcCpMbIiIicitMboiIiMitMLkhIpeWnJyM1atXIycnx9mhFMvp06fxxx9/ODsMogqF
5ReIyC5//fUXrl69CsBUFblmzZpo3bq13bWHEhMTsWPHDgwfPrxI9Yr++ecfjBo1CsnJyahUqVKB
/enp6fjtt9/Qp08fBAcH292vI5w7dw4xMTF4+OGHzdvWrl2LnTt3onfv3k6MjKhi4ZMbIrLLV199
hSlTpmDDhg1YuXIlhg0bhiZNmphrqhUmKioKo0aNQnZ2dqnGdePGDYwaNQrnz58v1X6LY+PGjXjz
zTedHQZRhccnN0Rkt2bNmmH16tUAgKysLHTo0AFTpkzBli1bAAC3b9/GoUOH4OnpidatWyMwMBCA
6enKzp07AQDr1q2DVqtFnTp18NBDD2Hjxo0ATE+D6tWrh5YtW0KSpFKP/dKlSzh9+jSqVq2K1q1b
Q6vVmvedPn0aCQkJ6NatG06ePIlbt26hTZs2qFq1ar4+DAYD9u3bB51Oh5YtWyI9PR0XLlxA//79
cfnyZZw6dcr8Gg0A2rdvb26r1+tt9k1EpYfJDREVi5eXFx555BEsX74cgOnJzsyZM9GuXTsoioLI
yEh89913GDZsGDIyMrBnzx4AwKZNm6BWq9GtWzc0bNgQGzZsAADodDocPXoUtWrVwtatW+Hn51cq
cRoMBjz33HPYvHkzOnTogNjYWGRkZGDjxo1o0qQJANOro2XLlsHf3x+VK1dGZmYm/v77b/z+++/o
3r07AFPRv969e+P69eto2bIlTp06hUaNGiEuLg79+/fHtWvXcObMGSQnJ5uvKS+BiY+PR4cOHaz2
TUSlTBAR2eHJJ58UvXv3zrdt8ODBolWrVmL//v3C399fnD171rxvw4YNwt/fXyQmJgohhDh48KAA
INLS0qyeQ6fTiQ4dOohZs2aZtx05ckQAEMnJyRbbREVFCQBi7969Fvd/+OGHomXLliI1NdW8bcqU
KaJLly7m7999910hSZLYtWuXedv48eNFr169zN+/+eabon79+iIpKUkIIURcXJyoUqWKaNSokfmY
OXPmiDZt2uQ7vz19E1Hp4pMbIrJbQkKCeebSvn378Ouvv2LlypVYvHgxGjZsiDNnzuD06dMQQkAI
gezsbBw7dgx9+/a12W9kZCSio6ORlZWFsLAwHD58uNRi/umnn9C5c2ds27bNHFflypVx8OBBZGdn
w9PTEwDQuHFj9OzZ09yuR48eeOutt8zfr127Fs8995z5VVv16tXx5JNPml/J2VJY30RUupjcEJHd
bt26hQ0bNkCj0SAsLAxHjhxBmzZt8OOPPyI5ORlr167Nd/yQIUPg5eVls7++ffvi1q1beOihh+Dv
74+oqCh4eHiUWsxXr15FcHBwgdhGjBiBzMxMc3ITFBSUb79Wq803+DkmJgZ16tTJd8z931tTWN9E
VLqY3BCR3e4dUHwvf39/NGzY0OI+Wz7//HNotVpcu3bNPD38tddew+7du0sjXHNs//rXv/DGG2+U
qJ+goCDcuXMn37bk5OQS9UlEjsGp4ERUYv369cMff/yBqKiofNtv3rxpXnzP19cXAPI9sbhx4wYe
eOABc2KTk5ODX3/9tdRj+/HHH6HX6/Ntj4uLK1I/Xbp0Mc/sAgAhBDZt2pTvGF9fXz6RIXIBfHJD
RCU2fvx4rF+/Hl26dMHLL7+MatWq4dSpU9iyZQtOnjxpnuYdGBiImTNnIjw8HHXr1sXgwYMxYsQI
NGjQANWqVcPSpUtx69Yt+Pv7FzmGP/74A7Gxsfm2PfLII5g7dy66deuGDh064KmnnoJarca+ffuQ
lZWVL1kpzDvvvIP27dvjySefRI8ePfDrr78iOjo638KBbdu2xfnz5/Hpp5+iRo0a+aaCE1HZYXJD
RHbp1KlTgdcyedRqNTZt2oT//e9/+OOPPxATE4OWLVviww8/hLe3NwDA29sbf/zxB5YuXYpNmzah
S5cueOmll7Bx40Zs3LgRcXFxmDBhAvz8/HD06FFz30FBQXj88cetjsPx8/PD448/jnPnzuHcuXP5
9rVv3x716tXDyZMnsXTpUhw7dgx+fn4YNmwYhg0bZj6uWbNmBfqtXbs2hg4dav7+wQcfxKFDh/Dd
d9/h+PHjGDZsGDp06JDvSVPHjh2xZs0a7NixA0ePHkXVqlXt6puISpckhBDODoKIyNXl5OQgOzs7
3/o73bp1Q7NmzbBgwQInRkZE9+OTGyIiO+Tk5CA8PBwjRoxAUFAQNmzYgHPnzuHHH390dmhEdB8O
KCYisoO3tzfWrl0LnU6HI0eOoHv37jh79iwaNGjg7NCI6D58LUVERERuhU9uiIiIyK0wuSEiIiK3
wuSGiIiI3AqTGyIiInIrTG6IiIjIrTC5ISIiIrfC5IaIiIjcCpMbIiIicitMboiIiMit/D8HzJbB
wxavJgAAAABJRU5ErkJggg==
AI_EOF

cat > set8/q1/code.py <<'AI_EOF'
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

df = sns.load_dataset('tips')
X, y = df.total_bill.values, df.tip.values

def lwr(x, tau=5):
    W = np.exp(-(X-x)**2/(2*tau**2))
    A = np.c_[np.ones(len(X)), X]
    t = np.linalg.pinv(A.T @ np.diag(W) @ A) @ A.T @ np.diag(W) @ y
    return t[0] + t[1]*x

xx = np.linspace(X.min(), X.max(), 100)
yy = [lwr(x) for x in xx]

plt.scatter(X, y)
plt.plot(xx, yy)
plt.xlabel('Total Bill')
plt.ylabel('Tip')
plt.title('Locally Weighted Regression')
plt.show()
AI_EOF

base64 -d > set8/q1/output.png <<'AI_EOF'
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
Zr1en5OT09HRobZkdu7c+eKLL06fPj0uLu7NN99sb2/3zRoeHi4sLDQajdHR0WvWrOnr61NVMl9/
/XVqaqryCKTNZjtx4gSx3K+0tFSSpM2bNxOOoqSkRBpl3rx5k5gMZSmoDQ4OpqWlVVRUjJn++eef
l5eXf/PNN2fPnp02bVpubu7w8LCqkrHb7YWFhU1NTbW1tffu3XvttdcGBweVWR9++OHx48crKyvt
dntPT8/bb7+tqmQSEhJKS0tbWlrOnz+/bNmyvLy8P/74g1hGa25u3rdvX2pqqm8K4QghFixY4PzH
mTNnJjMZL0KBEKKqqkp57fF4TCbTF198oby9deuWTqc7fPiwasPp7+9XCpWSRmRkZGVlpTLr8uXL
QojGxkbVhjNjxoz9+/cTi4/b7bZarbW1tUuWLNm0aRPfGcW2bdvS0tLGTJysZDhbCj2dnZ29vb05
OTnKW1mWMzMzGxsbVRvI7du3hRDPPPOMEKKlpeXevXu+cObNmzdr1ix1hjMyMnLkyJHBwUGbzUYs
PoWFha+//rovCr4zPh0dHRaLZfbs2fn5+V1dXZOYDA82h57e3l4hRHx8vG9KfHy8MlGFPB7P5s2b
s7Kynn/+eSUcrVZrMBjUHM7FixdtNtvw8HB0dHRVVdX8+fMdDgexCCGOHDly4cKF5ubmMf9QhJOZ
mXnw4MG5c+c6nc7t27e//PLLly5dmqxkKEsI+YPfS5cu+S6FQwgxd+5ch8Nx+/btn376qaCgwG63
k4kQoru7e9OmTbW1tVFRUaQxxooVK5QXqampmZmZSUlJR48e1ev1k/JhuIgXekwmkxBidJOYvr4+
ZaLabNy4sbq6uq6uzjfoiclkunv37q1bt9QcjlarTUlJWbRo0c6dO9PS0srKyohFCNHS0tLf35+R
kaHRaDQajd1uLy8v12g08fHxhDOawWB47rnnrly5MllfG8pS6ElOTjaZTKdOnVLeulyus2fP2mw2
VYXg9Xo3btxYVVV1+vTp5ORk3/RFixZFRkb6wmlvb+/q6lJbOKN5PJ47d+4QixAiOzv74sWLjn8s
Xrw4Pz9feUE4ow0MDFy9etVsNk/a14ZGbkHeaqi1tbW1tVUIsWfPntbW1uvXr3u93tLSUoPBcOzY
sba2try8vOTk5KGhIVUls379elmW6+vrfU1a//77b2XWBx98MGvWrNOnT58/f95ms9lsNlUlU1xc
bLfbOzs729raiouLJUk6efIksdzP1xKPcLxe75YtW+rr6zs7OxsaGnJycmJjY/v7+ycrGcpSUKur
qxtzGFFQUKC0Ef/000/j4+N1Ol12dnZ7e7sKW8yPceDAAWXW0NDQhg0bZsyYMXXq1LfeesvpdKoq
mffffz8pKUmr1c6cOTM7O1upScQyflkinLVr15rNZq1W++yzz65du/bKlSuTmAwDWwAAggj3lgAA
lCUAAChLAADKEgAAlCUAAGUJAADKEgCAsgRgYowZjNgf165dkyTJ4XAIIerr6yVJUroyO3jw4Oge
oAHKEhDOxeOBSkpKxi8bT+y9997zbcVoNC5fvrytrU2ZlZiY6HQ6ldE9AMoSoEa+7vj27t0bExPj
e/vxxx9P3EaXL1+ubOXUqVMajeaNN95Qpk+ZMsVkMmk0DFUDyhKgVqZ/yLIsSZLyOi4ubs+ePQkJ
CTqdLj09vaamRllY6eb8hRdekCRp6dKlQojm5uZXX301NjZWluUlS5ZcuHDBn43qdDplQ+np6cXF
xd3d3X/++WegzsYAyhIQbsrKyr788svdu3e3tbXl5uauXr26o6NDCHHu3DkhxG+//eZ0On/++Wch
hNvtLigoOHPmTFNTk9VqXblypdvt9n9DAwMDP/74Y0pKitFoJHaEE075gUDavXv3J5988s477wgh
du3aVVdXt3fv3oqKipkzZwohjEajbxS1ZcuW+f7q22+/NRgMdrvdd1HuYaqrq6Ojo4UQg4ODZrO5
uro6IoKDS3C2BOBBXC5XT09PVlaWb0pWVtbly5cfuHBfX9+6deusVqssyzExMQMDA11dXY/cxCuv
vKKMYnfu3Lnc3NwVK1Zcv36d5MHZEoB/q6Cg4MaNG2VlZUlJSTqdzmaz3b1795F/NW3atJSUFOX1
/v37ZVn+7rvvduzYQZ7gbAnAWDExMRaLpaGhwTeloaFh/vz5QgitViuEGBkZGT2rqKho5cqVCxYs
0Ol0f/311+NuTpKkiIiIoaEhkgdnSwAebOvWrdu2bZszZ056evqBAwccDsehQ4eEEHFxcXq9vqam
JiEhISoqSpZlq9X6ww8/LF682OVybd26Va/X+7P+O3fu9Pb2CiFu3rz51VdfDQwMrFq1itjB2RKA
BysqKvroo4+2bNmycOHCmpqaX3/91Wq1CiE0Gk15efm+ffssFkteXp4Q4vvvv79582ZGRsa7775b
VFQUFxfnz/pramrMZrPZbM7MzGxubq6srFSamwNhg0HTAQCcLQEGFoUGAAAAM0lEQVQAQFkCAFCW
AACgLAEAKEsAAFCWAACUJQAAKEsAAMoSAACUJQAAZQkAAMoSAADifyOyNEoy4daSAAAAAElFTkSu
QmCC
AI_EOF

cat > set8/q2/code.py <<'AI_EOF'
# OR Gate using ANN

def step_function(z):
    if z >= 0:
        return 1
    else:
        return 0


# Weights and bias
w1 = 1
w2 = 1
b = -0.5

# OR gate input combinations
inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

print("x1  x2  Output")

for x1, x2 in inputs:
    # Weighted sum
    z = x1 * w1 + x2 * w2 + b

    # Activation
    output = step_function(z)

    print(x1, " ", x2, " ", output)
AI_EOF

cat > set8/q2/output.txt <<'AI_EOF'
x1  x2  Output
0   0   0
0   1   1
1   0   1
1   1   1
AI_EOF

cat > set9/q1/code.py <<'AI_EOF'
from transformers import pipeline

bot = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")

q = input("Ask a question: ")
reply = bot([{"role": "user", "content": q}], max_new_tokens=200)
print("AI:", reply[0]["generated_text"][-1]["content"])
AI_EOF

cat > set9/q1/output.txt <<'AI_EOF'
Ask a question: What is artificial intelligence? Answer in 3 lines.
AI: Artificial Intelligence (AI) refers to the simulation of human intelligence processes by computer systems, enabling them to perform tasks that typically require human intelligence, such as visual perception, speech recognition, decision-making, and learning without being explicitly programmed. AI involves developing algorithms and models that can process and analyze data, learn from experiences, and make decisions or take actions based on those decisions.
AI_EOF

cat > set9/q2/code.py <<'AI_EOF'
# OR Gate using ANN

def step_function(z):
    if z >= 0:
        return 1
    else:
        return 0


# Weights and bias
w1 = 1
w2 = 1
b = -0.5

# OR gate input combinations
inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

print("x1  x2  Output")

for x1, x2 in inputs:
    # Weighted sum
    z = x1 * w1 + x2 * w2 + b

    # Activation
    output = step_function(z)

    print(x1, " ", x2, " ", output)
AI_EOF

cat > set9/q2/output.txt <<'AI_EOF'
x1  x2  Output
0   0   0
0   1   1
1   0   1
1   1   1
AI_EOF

cat > set10/q1/code.py <<'AI_EOF'
W = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
b = list("123456789")

def show():
    for r in (0, 3, 6): print(*b[r:r+3])

def win(p):
    return any(all(b[i] == p for i in w) for w in W)

def free():
    return [i for i in range(9) if b[i] not in "XO"]

def mm(mx):
    if win('O'): return 1, 0
    if win('X'): return -1, 0
    if not free(): return 0, 0
    s = []
    for i in free():
        c = b[i]
        b[i] = 'O' if mx else 'X'
        s.append((mm(not mx)[0], i))
        b[i] = c
    return max(s) if mx else min(s)

while free():
    show()
    m = int(input("Move 1-9: ")) - 1
    if m not in free(): continue
    b[m] = 'X'
    if win('X') or not free(): break
    b[mm(True)[1]] = 'O'
    if win('O'): break

show()
print("You win!" if win('X') else "AI wins!" if win('O') else "Draw!")
AI_EOF

cat > set10/q1/output.txt <<'AI_EOF'
1 2 3
4 5 6
7 8 9
Move 1-9: 5
1 2 3
4 X 6
7 8 O
Move 1-9: 1
X 2 3
4 X 6
O 8 O
Move 1-9: 8
X O 3
4 X 6
O X O
Move 1-9: 6
X O 3
O X X
O X O
Move 1-9: 3
X O X
O X X
O X O
Draw!
AI_EOF

cat > set10/q2/code.py <<'AI_EOF'
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

np.random.seed(0)
W1, b1 = np.random.rand(2, 4), np.zeros(4)
W2, b2 = np.random.rand(4, 1), np.zeros(1)
sig = lambda z: 1 / (1 + np.exp(-z))

for epoch in range(10001):
    h = sig(X @ W1 + b1)                # feed forward
    o = sig(h @ W2 + b2)
    error = y - o                       # error
    d2 = error * o * (1 - o)            # back propagation
    d1 = d2 @ W2.T * h * (1 - h)
    W2 += h.T @ d2; b2 += d2.sum(0)     # update weights
    W1 += X.T @ d1; b1 += d1.sum(0)
    if epoch % 2000 == 0: print("Epoch", epoch, "Error:", round(np.mean(error**2), 4))

print("Output:", o.round(2).ravel())
AI_EOF

cat > set10/q2/output.txt <<'AI_EOF'
Epoch 0 Error: 0.3632
Epoch 2000 Error: 0.001
Epoch 4000 Error: 0.0004
Epoch 6000 Error: 0.0002
Epoch 8000 Error: 0.0002
Epoch 10000 Error: 0.0001
Output: [0.01 0.99 0.99 0.01]
AI_EOF

cat > set11/q1/code.py <<'AI_EOF'
import numpy as np

S = tuple(map(int, (input("Start (9 nums, 0=blank): ") or "1 2 3 4 0 6 7 5 8").split()))
G = tuple(map(int, (input("Goal  (9 nums, 0=blank): ") or "1 2 3 4 5 6 7 8 0").split()))

def nbrs(s):
    i = s.index(0)
    for j in (i+3, i-3, i+1, i-1):
        if 0 <= j < 9 and (abs(i-j) == 3 or i//3 == j//3):
            l = list(s); l[i], l[j] = l[j], l[i]; yield tuple(l)

q = [[S]]
while q:
    p = q.pop()
    if p[-1] == G: break
    for x in nbrs(p[-1]):
        if x not in p: q.append(p + [x])

print(f"\nDFS: goal found, path length {len(p)-1} moves\n")
for s in p[:3] + p[-3:]: print(np.array(s).reshape(3, 3), "\n")
AI_EOF

cat > set11/q1/output.txt <<'AI_EOF'
Start (9 nums, 0=blank): 1 2 3 4 0 6 7 5 8
Goal  (9 nums, 0=blank): 1 2 3 4 5 6 7 8 0

DFS: goal found, path length 2602 moves

[[1 2 3]
 [4 0 6]
 [7 5 8]] 

[[1 2 3]
 [0 4 6]
 [7 5 8]] 

[[0 2 3]
 [1 4 6]
 [7 5 8]] 

[[1 2 0]
 [4 5 3]
 [7 8 6]] 

[[1 2 3]
 [4 5 0]
 [7 8 6]] 

[[1 2 3]
 [4 5 6]
 [7 8 0]] 

AI_EOF

cat > set11/q2/code.py <<'AI_EOF'
import tensorflow as tf
n, u = tf.keras.applications.mobilenet_v2, tf.keras.utils

model = n.MobileNetV2(weights="imagenet")
img = u.img_to_array(u.load_img(input("Enter image path: "), target_size=(224, 224)))
p = model.predict(n.preprocess_input(img[None]), verbose=0)

print("Detected:", n.decode_predictions(p, 1)[0][0][1])
print("Result:", "Dog" if p[0, 151:269].sum() > p[0, 281:294].sum() else "Cat")
AI_EOF

cat > set11/q2/output.txt <<'AI_EOF'
Enter image path: dog.jpg
Detected: Labrador_retriever
Result: Dog

Enter image path: cat.jpg
Detected: lynx
Result: Cat
AI_EOF

cat > set12/q1/code.py <<'AI_EOF'
import pandas as pd

df = pd.read_csv('enjoysport.csv')
pos = df[df['EnjoySport'] == 'Yes'].iloc[:, :-1]
hypothesis = [c.iloc[0] if c.nunique() == 1 else '?' for _, c in pos.items()]

print("Final Hypothesis:", hypothesis)
AI_EOF

cat > set12/q1/enjoysport.csv <<'AI_EOF'
Sky,AirTemp,Humidity,Wind,Water,Forecast,EnjoySport
Sunny,Warm,Normal,Strong,Warm,Same,Yes
Sunny,Warm,High,Strong,Warm,Same,Yes
Rainy,Cold,High,Strong,Warm,Change,No
Sunny,Warm,High,Strong,Cool,Change,Yes
AI_EOF

cat > set12/q1/output.txt <<'AI_EOF'
Final Hypothesis: ['Sunny', 'Warm', '?', 'Strong', '?', '?']
AI_EOF

cat > set12/q2/code.py <<'AI_EOF'
from collections import deque
import numpy as np

S = tuple(map(int, (input("Start (9 nums, 0=blank): ") or "1 2 3 4 0 6 7 5 8").split()))
G = tuple(map(int, (input("Goal  (9 nums, 0=blank): ") or "1 2 3 4 5 6 7 8 0").split()))

def nbrs(s):
    i = s.index(0)
    for j in (i+3, i-3, i+1, i-1):
        if 0 <= j < 9 and (abs(i-j) == 3 or i//3 == j//3):
            l = list(s); l[i], l[j] = l[j], l[i]; yield tuple(l)

q, seen = deque([[S]]), {S}
while q:
    p = q.popleft()
    if p[-1] == G: break
    for x in nbrs(p[-1]):
        if x not in seen: seen.add(x); q.append(p + [x])

print(f"\nBFS: goal found in {len(p)-1} moves\n")
for s in p: print(np.array(s).reshape(3, 3), "\n")
AI_EOF

cat > set12/q2/output.txt <<'AI_EOF'
Start (9 nums, 0=blank): 1 2 3 4 0 6 7 5 8
Goal  (9 nums, 0=blank): 1 2 3 4 5 6 7 8 0

BFS: goal found in 2 moves

[[1 2 3]
 [4 0 6]
 [7 5 8]] 

[[1 2 3]
 [4 5 6]
 [7 0 8]] 

[[1 2 3]
 [4 5 6]
 [7 8 0]] 

AI_EOF

echo "Done: created $(find . -type f | wc -l) files in $(pwd)"
find . -maxdepth 2 -type d | sort
