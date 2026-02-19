import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_eda_report():
    print("Generating EDA report...")
    file_path = r'c:\Users\student\Desktop\sequential data\emotion_sentimen_dataset.csv'
    
    # Load data
    df = pd.read_csv(file_path)
    
    # 1. Distribution of Emotions
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, x='Emotion', order=df['Emotion'].value_counts().index, palette='viridis')
    plt.title('Distribution of Emotions in Dataset')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('emotion_distribution.png')
    print("Saved emotion_distribution.png")
    
    # 2. Text Length Distribution
    df['text_length'] = df['text'].astype(str).apply(len)
    plt.figure(figsize=(10, 6))
    sns.histplot(df['text_length'], bins=50, kde=True, color='blue')
    plt.title('Distribution of Text Lengths')
    plt.xlabel('Length of Text (Characters)')
    plt.tight_layout()
    plt.savefig('text_length_distribution.png')
    print("Saved text_length_distribution.png")
    
    # 3. Simple statistics
    stats = {
        "Total Rows": len(df),
        "Unique Emotions": df['Emotion'].nunique(),
        "Avg Text Length": df['text_length'].mean()
    }
    
    with open('data_summary.txt', 'w') as f:
        f.write("Dataset Summary\n")
        f.write("===============\n")
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")
        f.write("\nValue Counts:\n")
        f.write(df['Emotion'].value_counts().to_string())
    
    print("Saved data_summary.txt")

if __name__ == "__main__":
    generate_eda_report()
