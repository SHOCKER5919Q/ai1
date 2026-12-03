import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
df = sns.load_dataset('iris')
X = df[['petal_length', 'petal_width']]
model = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = model.fit_predict(X)
plt.scatter(df['petal_length'], df['petal_width'], c=df['Cluster'])
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.title('K-Means Clustering')
plt.show()
