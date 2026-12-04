# AND Gate using ANN

def step_function(z):
    if z >= 0:
        return 1
    else:
        return 0


# Weights and bias
w1 = 1
w2 = 1
b = -1.5

# AND gate input combinations
inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

print("x1  x2  Output")

for x1, x2 in inputs:
    # Weighted sum
    z = x1 * w1 + x2 * w2 + b

    # Activation
    output = step_function(z)

    print(x1, " ", x2, " ", output)
