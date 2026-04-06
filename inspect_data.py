import pandas as pd

try:
    df = pd.read_csv('Housing.csv')
    print("Columns:", df.columns.tolist())
    print("\nHead:\n", df.head(3))
except Exception as e:
    print("Error:", e)
