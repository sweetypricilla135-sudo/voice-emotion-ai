import joblib
import librosa
import numpy as np
import os

# Feature extraction (same as training)
def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)

        mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sample_rate).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sample_rate).T, axis=0)

        return np.hstack([mfcc, chroma, contrast])
    except:
        print("Error processing:", file_path)
        return None

# Load model + scaler
model = joblib.load("emotion_model.pkl")
scaler = joblib.load("scaler.pkl")

# Folder containing test audios
folder = "test_audios"

print("\nTesting multiple audio files:\n")

for file in os.listdir(folder):
    if file.endswith(".wav"):
        file_path = os.path.join(folder, file)

        feature = extract_features(file_path)

        if feature is not None:
            feature = scaler.transform([feature])
            prediction = model.predict(feature)

            print(f"{file} --> {prediction[0]}")