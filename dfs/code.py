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
