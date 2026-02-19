# 🎭 Emotion Detection Project

This project implements a Sequential Deep Learning model (LSTM) to detect emotions from text.

## 📁 Project Structure
- `train_model.py`: Script to train the LSTM model.
- `inference.py`: Script to run simple text predictions in the terminal.
- `app.py`: Premium Gradio Web Interface for the model.
- `generate_eda.py`: Generates data visualizations and statistical summaries.
- `emotion_model.h5`: Trained Keras model.
- `tokenizer.pickle` & `label_encoder.pickle`: Preprocessing artifacts.
- `requirements.txt`: List of required Python packages.

## 🚀 How to Run

### 1. Setup Environment
Ensure you have Python installed, then run:
```bash
py -m pip install -r requirements.txt
```

### 2. Run the Web Interface
To start the interactive web application:
```bash
py app.py
```

### 3. Generate Data Report
To see a summary and visualizations of the dataset:
```bash
py generate_eda.py
```

### 4. Direct Inference
To run a quick test in the console:
```bash
py inference.py
```

## 📊 Outputs Generated
- `emotion_distribution.png`: Count of each emotion in the dataset.
- `text_length_distribution.png`: Histrogram of comment lengths.
- `data_summary.txt`: Statistical breakdown of the data.
- `label_encoder.pickle`: Class mappings.
