import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# 1. Load Data
print("Loading data...")
file_path = r'c:\Users\student\Desktop\sequential data\emotion_sentimen_dataset.csv'
# Use only a subset to speed up training as requested
df = pd.read_csv(file_path, nrows=100000)

# 2. Preprocessing
print("Preprocessing...")
texts = df['text'].astype(str).tolist()
labels = df['Emotion'].tolist()

# Encode labels
le = LabelEncoder()
encoded_labels = le.fit_transform(labels)
num_classes = len(le.classes_)

# Tokenization
max_words = 10000
max_len = 100
tokenizer = Tokenizer(num_words=max_words, lower=True)
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
X = pad_sequences(sequences, maxlen=max_len)
y = tf.keras.utils.to_categorical(encoded_labels, num_classes=num_classes)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Build Model
print("Building model...")
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(max_words, 64, input_length=max_len),
    tf.keras.layers.SpatialDropout1D(0.2),
    tf.keras.layers.LSTM(64, dropout=0.2, recurrent_dropout=0.2),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# 4. Train Model
print("Training model...")
# Less data and epochs as requested
epochs = 3
batch_size = 64

history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, 
                    validation_data=(X_test, y_test), verbose=1)

# 5. Save Model and artifacts
print("Saving model...")
model.save('emotion_model.h5')
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
with open('label_encoder.pickle', 'wb') as handle:
    pickle.dump(le, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("Training complete and model saved.")
