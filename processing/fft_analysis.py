import numpy as np


DEFAULT_N_FFT = 16384


def compute_fft(signal, samplerate=44100, n_fft=DEFAULT_N_FFT):
    """Backward-compatible FFT helper used by tests and visualization modules."""
    return calculate_fft(
        signal,
        samplerate=samplerate,
        n_fft=n_fft
    )


def compute_spectrum_db(magnitude, ref_val=1.0, min_db=-120.0):
    """Backward-compatible magnitude-to-dB helper."""
    return magnitude_to_db(
        magnitude,
        reference=ref_val,
        minimum_db=min_db
    )


def prepare_signal(signal):
    """
    Convert audio input to a clean float32 NumPy array.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim > 1:
        signal = signal.flatten()

    if len(signal) == 0:
        return signal

    # Remove DC component
    signal = signal - np.mean(signal)

    return signal


def apply_window(signal):
    """
    Apply a Hann window to reduce spectral leakage.
    """

    return signal * np.hanning(len(signal))


def calculate_fft(
    signal,
    samplerate=44100,
    n_fft=DEFAULT_N_FFT,
    zero_padding=True
):
    """
    Calculate a one-sided FFT.

    Parameters
    ----------
    signal:
        Audio samples.

    samplerate:
        Sampling frequency.

    n_fft:
        FFT size.

    zero_padding:
        If True, pad short signals to n_fft.
    """

    signal = prepare_signal(signal)

    if len(signal) == 0:
        return (
            np.array([]),
            np.array([])
        )

    # ---------------------------------------------------------
    # Prepare FFT input
    # ---------------------------------------------------------

    if len(signal) < n_fft:

        if zero_padding:

            padded = np.zeros(
                n_fft,
                dtype=np.float32
            )

            padded[:len(signal)] = signal

            signal = padded

        else:

            n_fft = len(signal)

    else:

        # Use the most recent n_fft samples.
        signal = signal[-n_fft:]

    # ---------------------------------------------------------
    # Window
    # ---------------------------------------------------------

    windowed = apply_window(signal)

    # ---------------------------------------------------------
    # FFT
    # ---------------------------------------------------------

    spectrum = np.fft.rfft(
        windowed,
        n=n_fft
    )

    magnitude = np.abs(spectrum)

    # Normalize magnitude.
    magnitude *= 2.0 / np.sum(
        np.hanning(n_fft)
    )

    frequencies = np.fft.rfftfreq(
        n_fft,
        d=1.0 / samplerate
    )

    return frequencies, magnitude


def magnitude_to_db(
    magnitude,
    reference=None,
    minimum_db=-120.0
):
    """
    Convert magnitude spectrum to decibels.
    """

    magnitude = np.asarray(
        magnitude,
        dtype=np.float64
    )

    if len(magnitude) == 0:
        return magnitude

    if reference is None:

        reference = np.max(
            magnitude
        )

    reference = max(
        float(reference),
        1e-12
    )

    db = 20.0 * np.log10(
        np.maximum(
            magnitude,
            1e-12
        ) / reference
    )

    return np.maximum(
        db,
        minimum_db
    )


def get_spectrum(
    signal,
    samplerate=44100,
    n_fft=DEFAULT_N_FFT,
    min_frequency=20.0,
    max_frequency=3000.0
):
    """
    Calculate a frequency spectrum limited to the
    useful acoustic RPM range.
    """

    frequencies, magnitude = calculate_fft(
        signal,
        samplerate=samplerate,
        n_fft=n_fft
    )

    if len(frequencies) == 0:
        return (
            np.array([]),
            np.array([]),
            np.array([])
        )

    mask = (
        (frequencies >= min_frequency) &
        (frequencies <= max_frequency)
    )

    frequencies = frequencies[mask]
    magnitude = magnitude[mask]

    db = magnitude_to_db(
        magnitude
    )

    return (
        frequencies,
        magnitude,
        db
    )


def find_peak(
    frequencies,
    magnitude,
    min_frequency=20.0,
    max_frequency=3000.0
):
    """
    Find the strongest spectral peak.

    Returns:
        {
            frequency,
            magnitude,
            index
        }
    """

    frequencies = np.asarray(
        frequencies
    )

    magnitude = np.asarray(
        magnitude
    )

    if len(frequencies) == 0:
        return None

    mask = (
        (frequencies >= min_frequency) &
        (frequencies <= max_frequency)
    )

    if not np.any(mask):
        return None

    valid_indices = np.where(mask)[0]

    local_magnitudes = magnitude[
        valid_indices
    ]

    local_index = np.argmax(
        local_magnitudes
    )

    index = valid_indices[
        local_index
    ]

    return {
        "frequency": float(
            frequencies[index]
        ),
        "magnitude": float(
            magnitude[index]
        ),
        "index": int(index)
    }


def parabolic_interpolation(
    frequencies,
    magnitude,
    index
):
    """
    Improve frequency estimation between FFT bins
    using parabolic interpolation.

    This gives better frequency precision than simply
    selecting the strongest FFT bin.
    """

    if index <= 0:
        return float(
            frequencies[index]
        )

    if index >= len(magnitude) - 1:
        return float(
            frequencies[index]
        )

    alpha = magnitude[index - 1]
    beta = magnitude[index]
    gamma = magnitude[index + 1]

    denominator = (
        alpha -
        2.0 * beta +
        gamma
    )

    if abs(denominator) < 1e-12:
        return float(
            frequencies[index]
        )

    offset = 0.5 * (
        (alpha - gamma) /
        denominator
    )

    bin_width = (
        frequencies[1] -
        frequencies[0]
    )

    refined_frequency = (
        frequencies[index] +
        offset * bin_width
    )

    return float(
        refined_frequency
    )


def detect_dominant_frequency(
    frequencies,
    magnitude,
    min_frequency=20.0,
    max_frequency=3000.0
):
    """
    Find the dominant frequency and refine it
    using parabolic interpolation.
    """

    peak = find_peak(
        frequencies,
        magnitude,
        min_frequency=min_frequency,
        max_frequency=max_frequency
    )

    if peak is None:
        return None

    refined_frequency = parabolic_interpolation(
        frequencies,
        magnitude,
        peak["index"]
    )

    return {
        "frequency": refined_frequency,
        "magnitude": peak["magnitude"],
        "index": peak["index"]
    }