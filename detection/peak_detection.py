import numpy as np
from scipy.signal import find_peaks


def detect_peaks(
    frequencies,
    magnitude,
    min_frequency=20.0,
    max_frequency=3000.0,
    prominence_ratio=0.03,
    distance_hz=15.0,
    max_peaks=30
):
    """
    Detect significant frequency peaks.

    Parameters
    ----------
    frequencies:
        FFT frequency array.

    magnitude:
        FFT magnitude array.

    min_frequency:
        Minimum frequency to analyze.

    max_frequency:
        Maximum frequency to analyze.

    prominence_ratio:
        Minimum peak prominence relative to the strongest peak.

    distance_hz:
        Minimum frequency separation between peaks.

    max_peaks:
        Maximum number of peaks returned.
    """

    frequencies = np.asarray(
        frequencies,
        dtype=np.float64
    )

    magnitude = np.asarray(
        magnitude,
        dtype=np.float64
    )

    if len(frequencies) == 0:
        return []

    if len(magnitude) == 0:
        return []

    if len(frequencies) != len(magnitude):
        return []

    # ---------------------------------------------------------
    # Limit frequency range
    # ---------------------------------------------------------

    mask = (
        (frequencies >= min_frequency) &
        (frequencies <= max_frequency)
    )

    if not np.any(mask):
        return []

    selected_frequencies = frequencies[mask]
    selected_magnitude = magnitude[mask]

    if len(selected_magnitude) < 3:
        return []

    maximum = np.max(
        selected_magnitude
    )

    if maximum <= 0:
        return []

    # ---------------------------------------------------------
    # Convert frequency distance to FFT bins
    # ---------------------------------------------------------

    if len(selected_frequencies) > 1:

        bin_width = np.median(
            np.diff(selected_frequencies)
        )

        distance_bins = max(
            1,
            int(
                np.ceil(
                    distance_hz /
                    max(bin_width, 1e-12)
                )
            )
        )

    else:

        distance_bins = 1

    # ---------------------------------------------------------
    # Peak prominence
    # ---------------------------------------------------------

    prominence = (
        maximum *
        prominence_ratio
    )

    # ---------------------------------------------------------
    # Find peaks
    # ---------------------------------------------------------

    peak_indices, properties = find_peaks(
        selected_magnitude,
        prominence=prominence,
        distance=distance_bins
    )

    if len(peak_indices) == 0:
        return []

    # ---------------------------------------------------------
    # Build peak information
    # ---------------------------------------------------------

    peaks = []

    prominences = properties.get(
        "prominences",
        np.zeros(len(peak_indices))
    )

    for i, index in enumerate(
        peak_indices
    ):

        frequency = (
            selected_frequencies[index]
        )

        amplitude = (
            selected_magnitude[index]
        )

        peak_prominence = (
            prominences[i]
            if i < len(prominences)
            else 0.0
        )

        peaks.append({
            "frequency": float(
                frequency
            ),

            "magnitude": float(
                amplitude
            ),

            "prominence": float(
                peak_prominence
            ),

            "relative_amplitude": float(
                amplitude / maximum
            )
        })

    # ---------------------------------------------------------
    # Sort by magnitude
    # ---------------------------------------------------------

    peaks.sort(
        key=lambda peak:
        peak["magnitude"],
        reverse=True
    )

    # ---------------------------------------------------------
    # Limit number of peaks
    # ---------------------------------------------------------

    peaks = peaks[:max_peaks]

    # Sort again by frequency for easier
    # harmonic analysis.
    peaks.sort(
        key=lambda peak:
        peak["frequency"]
    )

    return peaks


def strongest_peak(
    frequencies,
    magnitude,
    min_frequency=20.0,
    max_frequency=3000.0
):
    """
    Return the strongest detected peak.
    """

    peaks = detect_peaks(
        frequencies,
        magnitude,
        min_frequency=min_frequency,
        max_frequency=max_frequency
    )

    if not peaks:
        return None

    return max(
        peaks,
        key=lambda peak:
        peak["magnitude"]
    )


def find_nearest_peak(
    target_frequency,
    peaks,
    tolerance_hz=15.0
):
    """
    Find the detected peak closest to a target frequency.
    """

    if not peaks:
        return None

    closest = None
    smallest_error = float("inf")

    for peak in peaks:

        error = abs(
            peak["frequency"] -
            target_frequency
        )

        if error <= tolerance_hz:

            if error < smallest_error:

                smallest_error = error
                closest = peak

    return closest


def peak_exists(
    target_frequency,
    peaks,
    tolerance_hz=15.0
):
    """
    Check whether a peak exists near a target frequency.
    """

    return (
        find_nearest_peak(
            target_frequency,
            peaks,
            tolerance_hz
        )
        is not None
    )