import pandas as pd

# Load a small portion to check classes
df = pd.read_csv(r'c:\Users\student\Desktop\sequential data\emotion_sentimen_dataset.csv', nrows=10000)
print("Columns:", df.columns.tolist())
print("Unique Emotions:", df['Emotion'].unique())
print("Value Counts:\n", df['Emotion'].value_counts())
