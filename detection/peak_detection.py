import numpy as np
from scipy.signal import find_peaks


def detect_peaks(
    frequencies,
    magnitude,
    min_frequency=50,
    max_frequency=2000,
    prominence_ratio=0.05
):
    """
    Detect spectral peaks with parabolic sub-bin frequency refinement.
    """
    if len(frequencies) == 0 or len(magnitude) == 0:
        return []

    mask = (
        (frequencies >= min_frequency) &
        (frequencies <= max_frequency)
    )

    if not np.any(mask):
        return []

    selected_frequency = frequencies[mask]
    selected_magnitude = magnitude[mask]

    maximum = float(np.max(selected_magnitude))
    if maximum <= 0:
        return []

    prominence = maximum * prominence_ratio

    peaks, properties = find_peaks(
        selected_magnitude,
        prominence=prominence
    )

    results = []
    df = frequencies[1] - frequencies[0] if len(frequencies) > 1 else 1.0

    for i, peak in enumerate(peaks):
        raw_freq = float(selected_frequency[peak])
        peak_mag = float(selected_magnitude[peak])

        # Parabolic interpolation in log-magnitude for continuous frequency refinement
        refined_freq = raw_freq
        if 0 < peak < len(selected_magnitude) - 1:
            log_m = np.log(np.maximum(selected_magnitude, 1e-12))
            y0 = log_m[peak - 1]
            y1 = log_m[peak]
            y2 = log_m[peak + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                refined_freq = float(raw_freq + delta * df)

        results.append({
            "frequency": refined_freq,
            "raw_frequency": raw_freq,
            "magnitude": peak_mag,
            "prominence": float(properties["prominences"][i])
        })

    results.sort(
        key=lambda x: x["magnitude"],
        reverse=True
    )

    return results