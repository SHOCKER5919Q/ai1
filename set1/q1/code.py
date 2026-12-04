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
