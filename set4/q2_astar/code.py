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
