import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

df = sns.load_dataset('tips')
X, y = df.total_bill.values, df.tip.values

def lwr(x, tau=5):
    W = np.exp(-(X-x)**2/(2*tau**2))
    A = np.c_[np.ones(len(X)), X]
    t = np.linalg.pinv(A.T @ np.diag(W) @ A) @ A.T @ np.diag(W) @ y
    return t[0] + t[1]*x

xx = np.linspace(X.min(), X.max(), 100)
yy = [lwr(x) for x in xx]

plt.scatter(X, y)
plt.plot(xx, yy)
plt.xlabel('Total Bill')
plt.ylabel('Tip')
plt.title('Locally Weighted Regression')
plt.show()
