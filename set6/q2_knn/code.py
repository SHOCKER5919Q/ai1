import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
df = pd.read_csv("/content/Iris.csv")
X = df.iloc[:, :4]
y = df["Species"]
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=.2, random_state=42
)
k = int(input("Enter K: "))
m = KNeighborsClassifier(k)
m.fit(Xtr, ytr)
x = [float(input("Enter value: ")) for _ in range(4)]
print("Flower belongs to:", m.predict([x])[0])
