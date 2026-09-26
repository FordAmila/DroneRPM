import numpy as np


def calculate_snr(magnitude, frequencies, target_frequency):

    if len(magnitude) == 0:
        return 0.0

    signal_band = (
        np.abs(
            frequencies - target_frequency
        ) <= 10
    )

    noise_band = (
        np.abs(
            frequencies - target_frequency
        ) > 30
    )

    signal_values = magnitude[signal_band]
    noise_values = magnitude[noise_band]

    if len(signal_values) == 0 or len(noise_values) == 0:
        return 0.0

    signal_power = np.mean(
        signal_values ** 2
    )

    noise_power = np.mean(
        noise_values ** 2
    )

    if noise_power <= 1e-15:
        return 60.0

    snr = 10 * np.log10(
        signal_power / noise_power
    )

    return float(snr)


def calculate_confidence(
    snr,
    detection_score
):

    # Convert SNR to approximately 0-100.
    snr_score = np.clip(
        (snr + 5) / 25,
        0,
        1
    )

    peak_score = np.clip(
        detection_score,
        0,
        1
    )

    confidence = (
        0.65 * snr_score +
        0.35 * peak_score
    )

    return float(
        confidence * 100
    )