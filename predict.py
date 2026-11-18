"""
predict.py — Inference script for the ML-4812 severity-score regressor.

Usage
-----
    python predict.py                   # runs built-in demo record
    python predict.py '{"duration": 0, "protocol_type": "tcp", ...}'

The script accepts a single network event as a JSON string (or a Python
dict when imported as a module), validates the input, applies the saved
preprocessor, and returns the predicted severity score as a float.

All error messages are routed through utils/logger.py.
"""

import json
import sys
import numpy as np
import joblib
from pathlib import Path

from utils.config import load_config
from utils.logger import get_logger

logger = get_logger(__name__)

FEATURE_COLS = [
    'duration', 'protocol_type', 'service', 'flag',
    'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
    'hot', 'num_failed_logins', 'logged_in', 'num_compromised',
    'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count',
    'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate',
]

CATEGORICAL_COLS = ['protocol_type', 'service', 'flag']

CONTINUOUS_COLS = [c for c in FEATURE_COLS if c not in CATEGORICAL_COLS]


def _load_artifacts():
    """Load the saved scaler, label encoders, and regression model from disk.

    Returns:
        Tuple of (scaler, label_encoders, model).

    Raises:
        FileNotFoundError: If any required artefact is missing.
    """
    cfg = load_config()
    models_dir = Path(cfg['models']['output_dir'])

    scaler_path  = models_dir / 'scaler.joblib'
    le_path      = models_dir / 'label_encoders.joblib'
    model_path   = models_dir / 'rf_regressor.joblib'

    for p in [scaler_path, le_path, model_path]:
        if not p.exists():
            logger.error("Required artefact not found: %s", p)
            raise FileNotFoundError(f"Artefact missing: {p}")

    scaler         = joblib.load(scaler_path)
    label_encoders = joblib.load(le_path)
    model          = joblib.load(model_path)

    logger.info("Artefacts loaded from %s", models_dir)
    return scaler, label_encoders, model



def _validate_record(record: dict) -> None:
    """Validate that the input record contains all required feature keys.

    Args:
        record: Raw feature dictionary from the caller.

    Raises:
        ValueError: If any required key is missing or a value is not numeric
                    (for continuous features).
    """
    missing = [col for col in FEATURE_COLS if col not in record]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")

    for col in CONTINUOUS_COLS:
        val = record[col]
        try:
            float(val)
        except (TypeError, ValueError):
            raise ValueError(
                f"Feature '{col}' must be numeric; received: {val!r}"
            )



# Core prediction function

def predict_severity(record: dict) -> float:
    """Predict the severity score for a single network event.

    Args:
        record: Dictionary mapping feature names to raw values.
                Categorical features (protocol_type, service, flag) should
                be provided as their original string labels.

    Returns:
        Predicted severity score as a float in [0, 100].

    Raises:
        ValueError: If input validation fails.
        FileNotFoundError: If a required model artefact is absent.
    """
    logger.debug("Received record for prediction: %s", record)

    # 1. Validate
    _validate_record(record)

    # 2. Load artefacts
    scaler, label_encoders, model = _load_artifacts()

    # 3. Encode categoricals
    encoded = dict(record)
    for col in CATEGORICAL_COLS:
        le = label_encoders.get(col)
        if le is None:
            logger.warning("No label encoder found for '%s'; using 0.", col)
            encoded[col] = 0
            continue
        raw_val = str(encoded[col])
        if raw_val in le.classes_:
            encoded[col] = int(le.transform([raw_val])[0])
        else:
            logger.warning(
                "Unknown category '%s' for feature '%s'; defaulting to 0.",
                raw_val, col
            )
            encoded[col] = 0

    # 4. Assemble feature vector in the correct column order
    feature_vector = np.array(
        [[float(encoded[col]) for col in FEATURE_COLS]], dtype=np.float64
    )

    # 5. Scale
    feature_scaled = scaler.transform(feature_vector)

    # 6. Predict
    raw_score = float(model.predict(feature_scaled)[0])
    severity  = float(np.clip(raw_score, 0.0, 100.0))

    logger.info("Predicted severity score: %.4f", severity)
    return severity

def _demo_record() -> dict:
    """Return a representative demo record for smoke-testing."""
    return {
        'duration': 0, 'protocol_type': 'tcp', 'service': 'http',
        'flag': 'SF', 'src_bytes': 181, 'dst_bytes': 5450,
        'land': 0, 'wrong_fragment': 0, 'urgent': 0, 'hot': 0,
        'num_failed_logins': 0, 'logged_in': 1, 'num_compromised': 0,
        'root_shell': 0, 'su_attempted': 0, 'num_root': 0,
        'num_file_creations': 0, 'num_shells': 0, 'num_access_files': 0,
        'num_outbound_cmds': 0, 'is_host_login': 0, 'is_guest_login': 0,
        'count': 8, 'srv_count': 8, 'serror_rate': 0.0,
        'srv_serror_rate': 0.0, 'rerror_rate': 0.0, 'srv_rerror_rate': 0.0,
        'same_srv_rate': 1.0, 'diff_srv_rate': 0.0, 'srv_diff_host_rate': 0.0,
        'dst_host_count': 9, 'dst_host_srv_count': 9,
        'dst_host_same_srv_rate': 1.0, 'dst_host_diff_srv_rate': 0.0,
        'dst_host_same_src_port_rate': 0.11, 'dst_host_srv_diff_host_rate': 0.0,
        'dst_host_serror_rate': 0.0, 'dst_host_srv_serror_rate': 0.0,
        'dst_host_rerror_rate': 0.0, 'dst_host_srv_rerror_rate': 0.0,
    }


if __name__ == '__main__':
    if len(sys.argv) > 1:
        raw_input = sys.argv[1]
        try:
            record = json.loads(raw_input)
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse JSON input: %s", exc)
            sys.exit(1)
    else:
        logger.info("No input provided — using built-in demo record.")
        record = _demo_record()

    try:
        score = predict_severity(record)
        print(f"Predicted severity score: {score:.4f}")
    except (ValueError, FileNotFoundError) as exc:
        logger.error("Prediction failed: %s", exc)
        sys.exit(1)
