"""Member 3 - Machine Learning and Deep Learning risk prediction.

    from prediction import RiskPredictor
    predictor = RiskPredictor()            # loads src/prediction/artifacts/
    predictor.predict_all(patient)         # [ML prediction, DL prediction]

Educational simulation only: not a medical device.
"""

__all__ = ["InsufficientDataError", "RiskPredictor"]


def __getattr__(name: str):
    # Lazy imports keep `python -m prediction.train` free of runpy warnings
    # and avoid loading scikit-learn until a predictor is actually used.
    if name == "RiskPredictor":
        from .service import RiskPredictor

        return RiskPredictor
    if name == "InsufficientDataError":
        from .features import InsufficientDataError

        return InsufficientDataError
    raise AttributeError(f"module 'prediction' has no attribute {name!r}")
