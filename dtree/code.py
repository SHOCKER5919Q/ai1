import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

df = pd.read_csv("/content/salaries.csv")

X = df.iloc[:,:3].apply(lambda c: c.astype('category').cat.codes)
y = df.iloc[:,3]

model = DecisionTreeClassifier(max_depth=3).fit(X,y)

print("Accuracy:", model.score(X,y))

plot_tree(model, feature_names=X.columns, class_names=['<=100k','>100k'], filled=True)
plt.show()
