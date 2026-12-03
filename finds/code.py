import pandas as pd

df = pd.read_csv('enjoysport.csv')
pos = df[df['EnjoySport'] == 'Yes'].iloc[:, :-1]
hypothesis = [c.iloc[0] if c.nunique() == 1 else '?' for _, c in pos.items()]

print("Final Hypothesis:", hypothesis)
