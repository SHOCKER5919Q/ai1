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
