import streamlit as st
import joblib
import torch
import torch.nn as nn
import numpy as np
import librosa
from datasets import load_dataset
import os

st.set_page_config(page_title="Deepfake & Defect Detector", layout="centered")
st.title("AI Assignment #3 - Deepfake + Software Defect Predictor")
st.markdown("### Select Task → Upload → Choose Model → Get Prediction")

task = st.sidebar.selectbox("Choose Task", ["Urdu Deepfake Audio Detection", "Software Defect Prediction"])
model_choice = st.sidebar.selectbox("Model", ["SVM", "Logistic Regression", "Perceptron", "DNN"])

# Load models lazily
@st.cache_resource
def load_audio_models():
    svm = joblib.load("models/svm_audio.pkl")
    lr = joblib.load("models/logreg_audio.pkl")
    perc = joblib.load("models/perceptron_audio.pkl")
    scaler = joblib.load("models/scaler_audio.pkl")
    dnn = torch.load("models/dnn_audio.pth", map_location='cpu')
    dnn.eval()
    return svm, lr, perc, scaler, dnn

@st.cache_resource
def load_defect_models():
    lr = joblib.load("models/lr_defect.pkl")
    svm = joblib.load("models/svm_defect.pkl")
    perc = joblib.load("models/perceptron_online_defect.pkl")
    scaler = joblib.load("models/defect_scaler.pkl")
    config = joblib.load("models/dnn_defect_config.pkl")
    
    class DNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(config['input_size'], 128), nn.ReLU(),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, config['n_labels']), nn.Sigmoid()
            )
        def forward(self, x): return self.net(x)
    
    dnn = DNN()
    dnn.load_state_dict(torch.load("models/dnn_defect.pth", map_location='cpu'))
    dnn.eval()
    return lr, svm, perc, scaler, dnn, config

if task == "Urdu Deepfake Audio Detection":
    st.header("Upload Audio (WAV/MP3)")
    audio_file = st.file_uploader("Upload audio clip", type=["wav", "mp3"])
    
    if audio_file:
        # Preprocess audio
        audio, sr = librosa.load(audio_file, sr=16000)
        if len(audio) > 64000:
            audio = audio[:64000]
        else:
            audio = np.pad(audio, (0, 64000 - len(audio)))
        
        mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
        mfcc_mean = mfcc.mean(axis=1)
        mfcc_std = mfcc.std(axis=1)
        features = np.concatenate([mfcc_mean, mfcc_std]).reshape(1, -1)
        
        svm, lr, perc, scaler, dnn = load_audio_models()
        features_scaled = scaler.transform(features)
        
        if model_choice == "SVM":
            prob = svm.predict_proba(features_scaled)[0][1]
            pred = "Deepfake" if prob > 0.5 else "Bonafide"
        elif model_choice == "Logistic Regression":
            prob = lr.predict_proba(features_scaled)[0][1]
            pred = "Deepfake" if prob > 0.5 else "Bonafide"
        elif model_choice == "Perceptron":
            pred = "Deepfake" if perc.predict(features_scaled)[0] == 1 else "Bonafide"
            prob = 0.8 if pred == "Deepfake" else 0.2
        else:
            with torch.no_grad():
                spec = librosa.feature.melspectrogram(y=audio, sr=16000, n_mels=128)
                spec = librosa.power_to_db(spec, ref=np.max)
                spec = torch.tensor(spec.T).unsqueeze(0).unsqueeze(0)
                out = torch.sigmoid(dnn.conv(spec)).item()
                prob = out
                pred = "Deepfake" if out > 0.5 else "Bonafide"
        
        st.audio(audio_file)
        st.success(f"Prediction: **{pred}**")
        st.metric("Confidence", f"{prob:.2%}")

else:
    st.header("Enter Software Metrics")
    # You need to know feature names from CSV
    # For demo, we'll assume first 20 numerical features
    cols = ['loc', 'v(g)', 'ev(g)', 'iv(g)', 'n', 'v', 'l', 'd', 'i', 'e', 
            'b', 't', 'lOCode', 'lOComment', 'lOBlank', 'locCodeAndComment', 
            'uniq_Op', 'uniq_Opnd', 'total_Op', 'total_Opnd']  # Update as needed
    
    inputs = []
    for col in cols[:20]:
        val = st.number_input(col, value=0.0)
        inputs.append(val)
    
    if st.button("Predict Defects"):
        X = scaler.transform(np.array(inputs).reshape(1, -1))
        lr, svm, perc, scaler_d, dnn, config = load_defect_models()
        
        if model_choice == "DNN":
            with torch.no_grad():
                out = dnn(torch.FloatTensor(X)).numpy()[0]
            pred = (out > 0.5).astype(int)
            probs = out
        else:
            pred = svm.predict(X)[0] if model_choice == "SVM" else lr.predict(X)[0]
            probs = svm.predict_proba(X)[0] if model_choice == "SVM" else None
        
        st.write("Defect Predictions:", pred)
        st.write("Probabilities:", [f"{p:.2f}" for p in probs])