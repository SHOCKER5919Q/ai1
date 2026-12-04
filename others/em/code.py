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
