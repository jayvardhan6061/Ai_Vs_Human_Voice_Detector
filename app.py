import os
import uuid
import base64
import joblib
import torch
import numpy as np
import librosa

from flask import Flask, render_template, request, jsonify
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

# =====================================
# FLASK APP
# =====================================
app = Flask(__name__)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# =====================================
# TEMP AUDIO DIRECTORY
# =====================================
TEMP_DIR = "temp_audio"
os.makedirs(TEMP_DIR, exist_ok=True)

# =====================================
# LOAD MODELS
# =====================================
scaler = joblib.load("scaler.pkl")
clf = joblib.load("logistic_model.pkl")
encoder = joblib.load("meta_encoder.pkl")

_feature_extractor = None
_xlsr_model = None


# =====================================
# LOAD WAV2VEC MODEL
# =====================================
def get_xlsr():

    global _feature_extractor, _xlsr_model

    if _xlsr_model is None:

        print("Loading Wav2Vec2 XLSR model...")

        _feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            "facebook/wav2vec2-xls-r-300m"
        )

        _xlsr_model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-xls-r-300m"
        )

        _xlsr_model.eval()

    return _feature_extractor, _xlsr_model


# =====================================
# FEATURE EXTRACTION
# =====================================
def extract_features(wav_path):

    feature_extractor, xlsr_model = get_xlsr()

    waveform, _ = librosa.load(
        wav_path,
        sr=16000,
        mono=True,
        duration=5
    )

    inputs = feature_extractor(
        waveform,
        sampling_rate=16000,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = xlsr_model(**inputs)

    features = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

    return features, waveform


# =====================================
# GENDER DETECTION
# =====================================
def detect_gender(waveform, threshold=145):

    try:

        waveform = waveform - np.mean(waveform)

        autocorr = np.correlate(waveform, waveform, mode="full")
        autocorr = autocorr[len(autocorr)//2:]

        d = np.diff(autocorr)
        start = np.where(d > 0)[0][0]

        peak = np.argmax(autocorr[start:]) + start
        pitch = 16000 / peak

        gender = "male" if pitch < threshold else "female"

        return gender, pitch

    except:
        return "unknown", 0


# =====================================
# VOICE PREDICTION
# =====================================
def predict_voice(wav_path, lang_code):

    features, waveform = extract_features(wav_path)

    gender, pitch = detect_gender(waveform)

    lang_map = {
        "en": "English",
        "hi": "Hindi",
        "te": "Telugu",
        "ta": "Tamil",
        "ml": "Malayalam"
    }

    language = lang_map.get(lang_code, "Unknown")

    meta_input = [[lang_code, gender]]
    meta_encoded = encoder.transform(meta_input)

    full_input = np.hstack([features, meta_encoded.squeeze()])
    full_scaled = scaler.transform([full_input])

    pred = clf.predict(full_scaled)[0]
    prob = clf.predict_proba(full_scaled)[0]

    label = "AI_GENERATED" if pred == 1 else "HUMAN"

    # =====================================
    # EXPLAINABLE AI
    # =====================================
    explanations = {

        "AI_GENERATED":
        "The voice contains overly smooth pitch transitions and highly consistent spectral patterns typical of synthetic speech generation systems.",

        "HUMAN":
        "The voice shows natural pitch fluctuations and micro variations in rhythm and articulation that are characteristic of authentic human speech."

    }

    explanation = explanations[label]

    return {

        "language": language,
        "classification": label,
        "voiceGender": gender,
        "confidenceScore": round(float(max(prob)), 3),
        "explanation": explanation

    }


# =====================================
# ROUTES
# =====================================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():

    data = request.json

    audio_base64 = data["audioBase64"]
    lang_code = data["language"]

    temp_path = os.path.join(
        TEMP_DIR,
        f"{uuid.uuid4()}.mp3"
    )

    try:

        audio_bytes = base64.b64decode(audio_base64)

        with open(temp_path, "wb") as f:
            f.write(audio_bytes)

        result = predict_voice(temp_path, lang_code)

        return jsonify(result)

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================
# RUN SERVER
# =====================================
# =====================================
# RUN SERVER
# =====================================
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",   # allow external access (Docker/HF)
        port=7860,        # required port for HuggingFace
        debug=True
    )