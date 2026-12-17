from pathlib import Path
from math import gcd
import json, pickle, warnings
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly, spectrogram
from scipy.stats import entropy
from maad import sound as maad_sound, features as maad_features
from flask import Flask, request, jsonify, send_from_directory
import joblib

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
app = Flask(__name__, static_folder=None)
with open(MODELS / 'feature_columns.pkl', 'rb') as f:
    COLUMNS = pickle.load(f)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    MODELS_LOADED = {
        'Logistic Regression': joblib.load(MODELS / 'logistic_regression_model.pkl'),
        'Random Forest': joblib.load(MODELS / 'random_forest_model.pkl'),
    }

def feature_weight_metadata():
    forest = MODELS_LOADED['Random Forest'].named_steps['classifier']
    return [
        {'name': name, 'importance': float(value)}
        for name, value in zip(COLUMNS, forest.feature_importances_)
    ]

@app.get('/')
def home():
    return send_from_directory(ROOT, 'index.html')

@app.get('/model-info')
def model_info():
    return jsonify(
        model='Random Forest',
        version='saved-benchmark-2026-12',
        input_features=COLUMNS,
        feature_importance=feature_weight_metadata(),
        trees=int(MODELS_LOADED['Random Forest'].named_steps['classifier'].n_estimators),
        benchmark={'holdout_accuracy': 0.9690, 'holdout_f1': 0.9649, 'holdout_roc_auc': 0.9966, 'holdout_n': 903},
        benchmark_note='Saved holdout benchmark results; these are not geographic-site-held-out evaluation results.'
    )

@app.get('/<path:name>')
def static(name):
    if name.startswith(('models/', 'api_server.py')):
        return ('Not found', 404)
    return send_from_directory(ROOT, name)

def extract_features(file_storage):
    audio, sr = sf.read(file_storage.stream, dtype='float32', always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError('The audio is empty or invalid.')
    audio = audio[:int(sr * 30)]
    if len(audio) < sr * 30:
        raise ValueError('Please provide at least 30 seconds of audio; the trained models expect 30-second recordings.')
    target = 32000
    if sr != target:
        g = gcd(sr, target)
        audio = resample_poly(audio, target // g, sr // g).astype(np.float32)
    freq, _, S = spectrogram(audio, fs=target, nperseg=1024, noverlap=512, mode='psd')
    S = np.maximum(S, 1e-20)
    mean_s = S.mean(axis=1); prob = mean_s / mean_s.sum()
    frame = S.sum(axis=0); fp = frame / frame.sum()
    band = lambda lo, hi: float(S[(freq >= lo) & (freq < hi)].sum() / S.sum())
    proxy = np.abs(np.diff(S / np.maximum(S.sum(axis=0, keepdims=True), 1e-20), axis=1)).sum()
    # Match the project ACI extraction specification: first 30 s, mono, resampled to 16 kHz, 1024/512 amplitude spectrogram.
    audio16 = resample_poly(audio, 1, 2).astype(np.float32)
    Sxx, _, _, _ = maad_sound.spectrogram(audio16, fs=16000, window='hann', nperseg=1024, noverlap=512, mode='amplitude')
    _, _, aci = maad_features.acoustic_complexity_index(Sxx)
    return {
        'duration_seconds': 30.0,
        'spectral_centroid_hz': float((freq * prob).sum()),
        'spectral_entropy': float(entropy(prob) / np.log(len(prob))),
        'temporal_entropy': float(entropy(fp) / np.log(len(fp))),
        'low_band_energy': band(20, 500),
        'mid_band_energy': band(500, 2000),
        'high_band_energy': band(2000, 10000),
        'rms_amplitude': float(np.sqrt(np.mean(audio ** 2))),
        'spectral_complexity_proxy_per_second': float(proxy / 30.0),
        'aci': float(aci),
    }

def predict_from_features(feats):
    X = pd.DataFrame([[feats[c] for c in COLUMNS]], columns=COLUMNS)
    results = {}
    for name, model in MODELS_LOADED.items():
        p = model.predict_proba(X)[0]
        class_probabilities = {int(class_id): float(probability) for class_id, probability in zip(model.classes_, p)}
        predicted_class = int(model.classes_[int(np.argmax(p))])
        results[name] = {
            'class_id': predicted_class,
            'label': 'Healthy/High' if predicted_class == 1 else 'Degraded/Low',
            'probability': class_probabilities[predicted_class],
            'score_type': 'tree_vote_share' if name == 'Random Forest' else 'model_probability',
            'probabilities': {
                'Degraded/Low': class_probabilities.get(0, 0.0),
                'Healthy/High': class_probabilities.get(1, 0.0),
            }
        }
    return results

@app.post('/predict')
def predict():
    f = request.files.get('audio')
    if not f:
        return jsonify(error='Choose an audio file.'), 400
    try:
        feats = extract_features(f)
        results = predict_from_features(feats)
        return jsonify(features=feats, models=results, feature_importance=feature_weight_metadata(), model_version='saved-benchmark-2026-12', caveat='These are classifier outputs for the supplied acoustic features. Interpret them with independently documented field observations; the saved benchmark does not measure reef condition directly.')
    except Exception as e:
        return jsonify(error=str(e)), 400

@app.post('/predict-features')
def predict_features():
    payload = request.get_json(silent=True) or {}
    submitted = payload.get('features')
    if not isinstance(submitted, dict):
        return jsonify(error='Send a features object containing all ten numeric model inputs.'), 400
    missing = [column for column in COLUMNS if column not in submitted]
    if missing:
        return jsonify(error='Missing model inputs: ' + ', '.join(missing)), 400
    try:
        feats = {column: float(submitted[column]) for column in COLUMNS}
        if not np.isfinite(list(feats.values())).all():
            raise ValueError('All model inputs must be finite numbers.')
        results = predict_from_features(feats)
        return jsonify(features=feats, models=results, feature_importance=feature_weight_metadata(), model_version='saved-benchmark-2026-12', caveat='These are classifier outputs for the supplied acoustic features. Interpret them with independently documented field observations; the saved benchmark does not measure reef condition directly.')
    except (TypeError, ValueError) as e:
        return jsonify(error='All ten model inputs must be finite numbers. ' + str(e)), 400

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, debug=False)


