import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

df = sns.load_dataset('titanic')[['pclass','sex','age','fare','survived']].dropna()
df['sex'] = df['sex'].map({'male':0, 'female':1})

X = df.iloc[:,:4]
y = df.survived

model = DecisionTreeClassifier(max_depth=3).fit(X,y)

print("Accuracy:", model.score(X,y))

plot_tree(model, feature_names=X.columns, class_names=['No','Yes'], filled=True)
plt.show()
