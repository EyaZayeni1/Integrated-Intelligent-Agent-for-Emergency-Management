"""Small helpers shared by the environment tests."""

from datetime import datetime


def reading(minute: int, hr=80, bp=120, spo2=98.0, temp=37.0) -> dict:
    """A complete vital reading at 2026-01-01 09:<minute>."""
    return {
        "timestamp": datetime(2026, 1, 1, 9, minute),
        "heart_rate": hr,
        "systolic_blood_pressure": bp,
        "oxygen_saturation": spo2,
        "temperature_celsius": temp,
    }
