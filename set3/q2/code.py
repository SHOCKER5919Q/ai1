from itertools import permutations
N = int(input("Enter board size (N): "))
S = [list(p) for p in permutations(range(N))
     if len({r+c for r, c in enumerate(p)}) == len({r-c for r, c in enumerate(p)}) == N]
if S:
    print("Positions:", S[0], "\n")
    for r in S[0]: print(*('Q' if c == r else '.' for c in range(N)))
    print("\nTotal solutions:", len(S))
else: print("No solution")
