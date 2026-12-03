import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
df = sns.load_dataset('tips')
X = df[['total_bill', 'tip']]
model = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = model.fit_predict(X)
plt.scatter(df['total_bill'], df['tip'], c=df['Cluster'])
plt.xlabel('Total Bill')
plt.ylabel('Tip')
plt.title('K-Means Clustering')
plt.show()
