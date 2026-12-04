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
