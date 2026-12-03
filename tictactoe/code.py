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
