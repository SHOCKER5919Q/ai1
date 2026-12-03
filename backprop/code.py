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
