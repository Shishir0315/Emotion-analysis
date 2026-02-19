import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

# Load the saved model and artifacts
print("Loading model and tokenizer...")
model = tf.keras.models.load_model('emotion_model.h5')
with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)
with open('label_encoder.pickle', 'rb') as handle:
    le = pickle.load(handle)

def predict_emotion(text):
    max_len = 100
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=max_len)
    prediction = model.predict(padded, verbose=0)
    class_idx = np.argmax(prediction)
    emotion = le.classes_[class_idx]
    confidence = prediction[0][class_idx]
    return emotion, confidence

# Test with some examples
test_sentences = [
    "I am so happy today, everything is going perfectly!",
    "I seriously hate how this turned out, it's so frustrating.",
    "I feel a bit nervous about the upcoming results.",
    "I am feeling very virtuous today.",
    "I am so surprised by this news!"
]

print("\nRunning Inference Examples:")
print("-" * 30)
for sentence in test_sentences:
    emotion, confidence = predict_emotion(sentence)
    print(f"Text: {sentence}")
    print(f"Predicted Emotion: {emotion} (Confidence: {confidence:.2f})")
    print("-" * 30)
