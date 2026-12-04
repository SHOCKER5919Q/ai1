import pandas as pd, matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

df = pd.read_csv("salaries.csv").apply(lambda c: c.astype('category').cat.codes)
X, y = df.iloc[:, :3], df.iloc[:, 3]
m = DecisionTreeClassifier(max_depth=3).fit(X, y)
print("Accuracy:", m.score(X, y))
plot_tree(m, feature_names=X.columns, class_names=['<=100k', '>100k'], filled=True); plt.show()
