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
