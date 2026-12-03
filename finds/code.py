import pandas as pd
from io import StringIO

csv = """Sky,AirTemp,Humidity,Wind,Water,Forecast,EnjoySport
Sunny,Warm,Normal,Strong,Warm,Same,Yes
Sunny,Warm,High,Strong,Warm,Same,Yes
Rainy,Cold,High,Strong,Warm,Change,No
Sunny,Warm,High,Strong,Cool,Change,Yes"""

pos = pd.read_csv(StringIO(csv)).query("EnjoySport == 'Yes'").iloc[:, :-1]
print("Final Hyp:", [c.iloc[0] if c.nunique() == 1 else '?' for _, c in pos.items()])
