import librosa
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# -------------------------------
# STEP 1: Feature Extraction
# -------------------------------
def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)

        # MFCC (40)
        mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)

        # Chroma (12)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sample_rate).T, axis=0)

        # Spectral Contrast (7)
        contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sample_rate).T, axis=0)

        return np.hstack([mfcc, chroma, contrast])

    except:
        print("Error processing:", file_path)
        return None

# -------------------------------
# STEP 2: Load Dataset
# -------------------------------
X = []
y = []

dataset_path = "dataset"

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".wav"):
            file_path = os.path.join(root, file)

            emotion = file.split("-")[2]

            if emotion in ["01", "03", "04", "05"]:
                feature = extract_features(file_path)

                if feature is not None:
                    X.append(feature)

                    if emotion == "01":
                        y.append("neutral")
                    elif emotion == "03":
                        y.append("happy")
                    elif emotion == "04":
                        y.append("sad")
                    elif emotion == "05":
                        y.append("angry")

# -------------------------------
# STEP 3: Convert to numpy
# -------------------------------
X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))

# -------------------------------
# STEP 4: Scale Features
# -------------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -------------------------------
# STEP 5: Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# -------------------------------
# STEP 6: Train Model (SVM)
# -------------------------------
model = SVC(kernel='rbf')
model.fit(X_train, y_train)

# -------------------------------
# STEP 7: Evaluate Model
# -------------------------------
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

y_pred = model.predict(X_test)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------------------
# STEP 8: Save Model + Scaler
# -------------------------------
joblib.dump(model, "emotion_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and scaler saved!")

# -------------------------------
# STEP 9: Test with your voice
# -------------------------------
test_file = "test.wav"

if os.path.exists(test_file):
    feature = extract_features(test_file)

    if feature is not None:
        feature = scaler.transform([feature])   # VERY IMPORTANT
        prediction = model.predict(feature)

        print("\nPredicted Emotion:", prediction[0])
else:
    print("\nAdd test.wav file to test prediction")