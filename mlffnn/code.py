from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)

model = MLPClassifier(hidden_layer_sizes=(10, 10), max_iter=1000, random_state=42).fit(Xtr, ytr)

print("Accuracy:", model.score(Xte, yte))
print("Predicted:", model.predict(Xte[:10]))
print("Actual   :", yte[:10])
