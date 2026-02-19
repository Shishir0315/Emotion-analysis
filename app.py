import gradio as gr
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import os

# Set custom theme colors
theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="blue",
    neutral_hue="slate",
).set(
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
)

# Load the saved model and artifacts
print("Loading model and tokenizer...")
model_path = 'emotion_model.h5'
tokenizer_path = 'tokenizer.pickle'
le_path = 'label_encoder.pickle'

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file {model_path} not found. Please run train_model.py first.")

model = tf.keras.models.load_model(model_path)
with open(tokenizer_path, 'rb') as handle:
    tokenizer = pickle.load(handle)
with open(le_path, 'rb') as handle:
    le = pickle.load(handle)

def predict_emotion(text):
    if not text or text.strip() == "":
        return "Please enter some text.", {}
    
    max_len = 100
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=max_len)
    prediction = model.predict(padded, verbose=0)[0]
    
    # Get all probabilities for all classes
    class_probs = {le.classes_[i]: float(prediction[i]) for i in range(len(le.classes_))}
    
    # Sort and get top emotion
    sorted_probs = sorted(class_probs.items(), key=lambda x: x[1], reverse=True)
    top_emotion = sorted_probs[0][0]
    top_confidence = sorted_probs[0][1]
    
    return f"Predicted Emotion: **{top_emotion}** (Confidence: {top_confidence:.2f})", class_probs

# Build the Gradio Interface
with gr.Blocks(theme=theme, title="Emotion Intelligence AI") as demo:
    gr.Markdown(
        """
        # 🎭 Emotion Intelligence AI
        ### Decoding Sentiment and Emotion from Text Sequences
        Enter any sentence below and our deep learning model will analyze the underlying emotional tone.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=2):
            input_text = gr.Textbox(
                label="Input Text", 
                placeholder="Type how you are feeling...", 
                lines=4
            )
            submit_btn = gr.Button("Analyze Emotion", variant="primary")
            
            gr.Examples(
                examples=[
                    ["I am so happy today, everything is going perfectly!"],
                    ["I seriously hate how this turned out, it's so frustrating."],
                    ["I feel a bit nervous about the upcoming results."],
                    ["I am so surprised by this news!"],
                    ["This is just a neutral statement about the weather."]
                ],
                inputs=input_text
            )
            
        with gr.Column(scale=1):
            output_label = gr.Markdown("### Analysis Result")
            output_chart = gr.Label(label="Emotion Probabilities", num_top_classes=5)
    
    submit_btn.click(
        fn=predict_emotion, 
        inputs=input_text, 
        outputs=[output_label, output_chart]
    )

if __name__ == "__main__":
    print("Starting Gradio server...")
    demo.launch(share=False)
