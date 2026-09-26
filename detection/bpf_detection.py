import numpy as np

from .peak_detection import detect_peaks
from .harmonic_analysis import harmonic_score


def detect_bpf(
    frequencies,
    magnitude,
    min_rpm=1000,
    max_rpm=20000,
    blade_count=2
):
    """
    Detect the Blade Passing Frequency (BPF)
    from an FFT frequency spectrum.

    Parameters
    ----------
    frequencies : numpy.ndarray
        FFT frequency bins.

    magnitude : numpy.ndarray
        FFT magnitude values.

    min_rpm : float
        Minimum expected propeller RPM.

    max_rpm : float
        Maximum expected propeller RPM.

    blade_count : int
        Number of propeller blades.

    Returns
    -------
    dict or None
        Detection information, or None if no BPF is found.
    """

    if blade_count <= 0:
        return None

    if len(frequencies) == 0:
        return None

    if len(magnitude) == 0:
        return None

    # ----------------------------------------
    # Calculate expected BPF range
    # ----------------------------------------

    min_bpf = (min_rpm / 60.0) * blade_count
    max_bpf = (max_rpm / 60.0) * blade_count

    # ----------------------------------------
    # Detect frequency peaks
    # ----------------------------------------

    peaks = detect_peaks(
        frequencies,
        magnitude,
        min_frequency=min_bpf,
        max_frequency=max_bpf,
        prominence_ratio=0.03
    )

    if not peaks:
        return None

    # ----------------------------------------
    # Evaluate each candidate peak
    # ----------------------------------------

    candidates = []

    maximum_magnitude = max(
        peak["magnitude"]
        for peak in peaks
    )

    if maximum_magnitude <= 0:
        return None

    for peak in peaks:
        frequency = peak["frequency"]

        # Check harmonic relationship
        h_score = harmonic_score(
            frequency,
            peaks
        )

        # Relative amplitude
        amplitude_score = (
            peak["magnitude"] /
            maximum_magnitude
        )

        # Combined detection score
        total_score = (
            0.65 * amplitude_score +
            0.35 * h_score
        )

        candidates.append({
            "frequency": frequency,
            "magnitude": peak["magnitude"],
            "harmonic_score": h_score,
            "amplitude_score": amplitude_score,
            "score": total_score
        })

    # ----------------------------------------
    # Select strongest candidate
    # ----------------------------------------

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = candidates[0]
    best_freq = best["frequency"]

    # Identify harmonics (2x, 3x, 4x) for GUI visualization
    harmonics = []
    for h in [2, 3, 4]:
        expected_h = best_freq * h
        matched_peak = None
        for p in peaks:
            diff = abs(p["frequency"] - expected_h) / expected_h
            if diff <= 0.05:
                matched_peak = p
                break
        harmonics.append({
            "order": h,
            "expected": expected_h,
            "actual": matched_peak["frequency"] if matched_peak else expected_h,
            "magnitude": matched_peak["magnitude"] if matched_peak else 0.0,
            "found": matched_peak is not None
        })

    return {
        "bpf": best["frequency"],
        "magnitude": best["magnitude"],
        "score": best["score"],
        "peaks": peaks,
        "harmonics": harmonics,
        "candidates": candidates,
        "search_range": (min_bpf, max_bpf)
    }