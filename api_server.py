from pathlib import Path
from math import gcd
import pickle
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt, spectrogram
from scipy.stats import entropy
from maad import sound as maad_sound, features as maad_features
from flask import Flask, request, jsonify, send_from_directory
import joblib

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
TARGET_SAMPLE_RATE = 16000
WINDOW_SECONDS = 30
HIGHPASS_CUTOFF_HZ = 20.0
PSD_NPERSEG = 512
PSD_NOVERLAP = 256
ACI_NPERSEG = 1024
ACI_NOVERLAP = 512
MIN_AC_RMS = 1e-6
CLIPPING_THRESHOLD = 0.999
OOD_Z_LIMIT = 3.0
RMS_GAIN_CALIBRATION_Z = 2.0
RMS_QUADRATURE_Z = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
RMS_QUADRATURE_WEIGHTS = np.exp(-0.5 * RMS_QUADRATURE_Z ** 2)
RMS_QUADRATURE_WEIGHTS /= RMS_QUADRATURE_WEIGHTS.sum()

app = Flask(__name__, static_folder=None)
with open(MODELS / 'feature_columns.pkl', 'rb') as f:
    COLUMNS = pickle.load(f)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    MODELS_LOADED = {
        'Logistic Regression': joblib.load(MODELS / 'logistic_regression_model.pkl'),
        'Random Forest': joblib.load(MODELS / 'random_forest_model.pkl'),
    }

RMS_FEATURE_INDEX = COLUMNS.index('rms_amplitude')
MODEL_CAVEAT = (
    'These are classifier outputs for the supplied acoustic features. '
    'Interpret them with independently documented field observations; '
    'the saved benchmark does not measure reef condition directly.'
)

def feature_weight_metadata():
    saved_benchmark_importance = {
        'spectral_centroid_hz': 0.439070,
        'high_band_energy': 0.209353,
        'spectral_entropy': 0.084851,
        'rms_amplitude': 0.075622,
        'low_band_energy': 0.067780,
        'mid_band_energy': 0.064804,
        'temporal_entropy': 0.021199,
        'spectral_complexity_proxy_per_second': 0.021120,
        'aci': 0.016201,
        'duration_seconds': 0.000000,
    }
    return [
        {'name': name, 'importance': saved_benchmark_importance[name]}
        for name in COLUMNS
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

def preprocess_audio(file_storage):
    """Decode raw audio, validate signal quality, condition DC/rumble, and resample to 16 kHz."""
    audio, sr = sf.read(file_storage.stream, dtype='float32', always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError('The audio is empty or invalid.')
    if len(audio) < sr * WINDOW_SECONDS:
        raise ValueError('Please provide at least 30 seconds of audio; the trained models expect 30-second recordings.')

    original_duration = float(len(audio) / sr)
    clipping_fraction = float(np.mean(np.abs(audio) >= CLIPPING_THRESHOLD))
    dc_offset = float(np.mean(audio))
    # Strip hardware DC bias before resampling and RMS calculation.
    audio = (audio - dc_offset).astype(np.float32)

    if sr != TARGET_SAMPLE_RATE:
        g = gcd(sr, TARGET_SAMPLE_RATE)
        audio = resample_poly(audio, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)

    # Remove sub-20 Hz wave surge and mooring rumble below the 20 Hz low-band cutoff.
    sos = butter(4, HIGHPASS_CUTOFF_HZ, btype='highpass', fs=TARGET_SAMPLE_RATE, output='sos')
    audio = sosfiltfilt(sos, audio).astype(np.float32)

    ac_rms = float(np.sqrt(np.mean(audio ** 2)))
    if not np.isfinite(ac_rms) or ac_rms < MIN_AC_RMS:
        raise ValueError('The audio contains near-silent or flatlined signal after DC and rumble filtering.')

    window_samples = TARGET_SAMPLE_RATE * WINDOW_SECONDS
    n_windows = len(audio) // window_samples
    audio = audio[: n_windows * window_samples]

    meta = {
        'original_sample_rate_hz': int(sr),
        'analyzed_sample_rate_hz': TARGET_SAMPLE_RATE,
        'original_duration_seconds': round(original_duration, 2),
        'windows_analyzed': int(n_windows),
        'dc_offset_removed': dc_offset,
        'highpass_cutoff_hz': HIGHPASS_CUTOFF_HZ,
        'clipping_fraction': clipping_fraction,
        'ac_rms_amplitude': ac_rms,
    }
    return audio, meta


def extract_window_features(window_audio):
    """Extract the ten ecoacoustic and ACI predictors from a single 30 s 16 kHz mono window."""
    freq, _, S = spectrogram(
        window_audio,
        fs=TARGET_SAMPLE_RATE,
        nperseg=PSD_NPERSEG,
        noverlap=PSD_NOVERLAP,
        mode='psd',
    )
    S = np.maximum(S, 1e-20)
    total_energy = float(S.sum())
    mean_s = S.mean(axis=1)
    prob = mean_s / mean_s.sum()
    frame = S.sum(axis=0)
    fp = frame / frame.sum()
    band = lambda lo, hi: float(S[(freq >= lo) & (freq < hi)].sum() / total_energy)
    norm_frames = S / np.maximum(S.sum(axis=0, keepdims=True), 1e-20)
    proxy = float(np.abs(np.diff(norm_frames, axis=1)).sum())

    # Match the project ACI specification: 16 kHz, 1024/512 Hann amplitude spectrogram.
    Sxx, _, _, _ = maad_sound.spectrogram(
        window_audio,
        fs=TARGET_SAMPLE_RATE,
        window='hann',
        nperseg=ACI_NPERSEG,
        noverlap=ACI_NOVERLAP,
        mode='amplitude',
    )
    _, _, aci = maad_features.acoustic_complexity_index(Sxx)
    return {
        'duration_seconds': float(WINDOW_SECONDS),
        'spectral_centroid_hz': float((freq * prob).sum()),
        'spectral_entropy': float(entropy(prob) / np.log(len(prob))),
        'temporal_entropy': float(entropy(fp) / np.log(len(fp))),
        'low_band_energy': band(20, 500),
        'mid_band_energy': band(500, 2000),
        'high_band_energy': band(2000, 10000),
        'rms_amplitude': float(np.sqrt(np.mean(window_audio ** 2))),
        'spectral_complexity_proxy_per_second': float(proxy / WINDOW_SECONDS),
        'aci': float(aci),
    }


def extract_features_with_metadata(file_storage):
    """Run full raw-audio preprocessing and mean-pool window features."""
    audio, meta = preprocess_audio(file_storage)
    window_samples = TARGET_SAMPLE_RATE * WINDOW_SECONDS
    windows = [
        extract_window_features(audio[i * window_samples : (i + 1) * window_samples])
        for i in range(meta['windows_analyzed'])
    ]
    feats = {column: float(np.mean([w[column] for w in windows])) for column in COLUMNS}
    return feats, meta


def extract_features(file_storage):
    """Extract the ten ecoacoustic features from an uploaded WAV stream."""
    feats, _ = extract_features_with_metadata(file_storage)
    return feats


def _format_model_result(name, classes, probs):
    class_probabilities = {int(class_id): float(probability) for class_id, probability in zip(classes, probs)}
    predicted_class = int(classes[int(np.argmax(probs))])
    return {
        'class_id': predicted_class,
        'label': 'Healthy/High' if predicted_class == 1 else 'Degraded/Low',
        'probability': class_probabilities[predicted_class],
        'score_type': 'tree_vote_share' if name == 'Random Forest' else 'model_probability',
        'probabilities': {
            'Degraded/Low': class_probabilities.get(0, 0.0),
            'Healthy/High': class_probabilities.get(1, 0.0),
        },
    }


def predict_from_features(feats, uncalibrated_gain=False):
    """Run calibrated inference for both saved models, handling uncalibrated RMS gain and OOD inputs."""
    results, calibration = predict_with_calibration(feats, uncalibrated_gain=uncalibrated_gain)
    return results


def predict_with_calibration(feats, uncalibrated_gain=False):
    """Return model predictions alongside gain-calibration and out-of-domain diagnostics."""
    rf = MODELS_LOADED['Random Forest']
    lr = MODELS_LOADED['Logistic Regression']
    rf_scaler = rf.named_steps['scaler']
    lr_scaler = lr.named_steps['scaler']
    lr_clf = lr.named_steps['classifier']

    x_vec = np.array([feats[c] for c in COLUMNS], dtype=np.float64)
    z_vec = (x_vec - lr_scaler.mean_) / lr_scaler.scale_
    rms_z = float(z_vec[RMS_FEATURE_INDEX])
    gain_uncalibrated = bool(uncalibrated_gain or abs(rms_z) > RMS_GAIN_CALIBRATION_Z)
    ood_features = [
        COLUMNS[i]
        for i in range(len(COLUMNS))
        if abs(z_vec[i]) > OOD_Z_LIMIT and not (gain_uncalibrated and i == RMS_FEATURE_INDEX)
    ]

    # Random Forest: marginalize over training RMS distribution when hydrophone gain is uncalibrated.
    if gain_uncalibrated:
        rms_grid = rf_scaler.mean_[RMS_FEATURE_INDEX] + RMS_QUADRATURE_Z * rf_scaler.scale_[RMS_FEATURE_INDEX]
        rows = []
        for r in rms_grid:
            row = x_vec.copy()
            row[RMS_FEATURE_INDEX] = float(r)
            rows.append(row)
        X_grid = pd.DataFrame(rows, columns=COLUMNS)
        rf_probs = np.average(rf.predict_proba(X_grid), axis=0, weights=RMS_QUADRATURE_WEIGHTS)
    else:
        X = pd.DataFrame([x_vec], columns=COLUMNS)
        rf_probs = rf.predict_proba(X)[0]

    # Logistic Regression: neutralize uncalibrated hydrophone gain and bound extreme OOD z-scores.
    z_lr = z_vec.copy()
    if gain_uncalibrated:
        z_lr[RMS_FEATURE_INDEX] = 0.0
    z_bounded = OOD_Z_LIMIT * np.tanh(z_lr / OOD_Z_LIMIT)
    logit = float(np.dot(z_bounded, lr_clf.coef_[0]) + lr_clf.intercept_[0])
    p_pos = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))
    lr_probs = np.array([1.0 - p_pos, p_pos]) if int(lr.classes_[1]) == 1 else np.array([p_pos, 1.0 - p_pos])

    results = {
        'Logistic Regression': _format_model_result('Logistic Regression', lr.classes_, lr_probs),
        'Random Forest': _format_model_result('Random Forest', rf.classes_, rf_probs),
    }
    calibration = {
        'gain_uncalibrated': gain_uncalibrated,
        'rms_z_score': round(rms_z, 2),
        'ood_features': ood_features,
    }
    return results, calibration


def _prediction_payload(feats, results, calibration, preprocessing=None):
    payload = {
        'features': feats,
        'models': results,
        'calibration': calibration,
        'feature_importance': feature_weight_metadata(),
        'model_version': 'saved-benchmark-2026-12',
        'caveat': MODEL_CAVEAT,
    }
    if preprocessing is not None:
        payload['preprocessing'] = preprocessing
    return payload


@app.post('/predict')
def predict():
    f = request.files.get('audio')
    if not f:
        return jsonify(error='Choose an audio file.'), 400
    try:
        feats, preprocessing = extract_features_with_metadata(f)
        results, calibration = predict_with_calibration(feats, uncalibrated_gain=True)
        return jsonify(**_prediction_payload(feats, results, calibration, preprocessing=preprocessing))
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
        results, calibration = predict_with_calibration(feats, uncalibrated_gain=False)
        return jsonify(**_prediction_payload(feats, results, calibration))
    except (TypeError, ValueError) as e:
        return jsonify(error='All ten model inputs must be finite numbers. ' + str(e)), 400

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, debug=False)


