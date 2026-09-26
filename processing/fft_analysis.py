import numpy as np


def get_window(window_type, length):
    """
    Returns the specified window array.
    """
    if window_type == "blackman":
        return np.blackman(length)
    elif window_type == "flattop":
        # Flat top window gives highest amplitude accuracy
        a0, a1, a2, a3, a4 = 0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368
        n = np.arange(length)
        return (
            a0
            - a1 * np.cos(2 * np.pi * n / (length - 1))
            + a2 * np.cos(4 * np.pi * n / (length - 1))
            - a3 * np.cos(6 * np.pi * n / (length - 1))
            + a4 * np.cos(8 * np.pi * n / (length - 1))
        )
    elif window_type == "hamming":
        return np.hamming(length)
    else:
        # Default: Hanning
        return np.hanning(length)


def compute_fft(signal, sample_rate, window_type="hanning"):
    """
    Compute single-sided FFT spectrum with windowing and amplitude normalization.
    """
    if signal is None or len(signal) == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    n = len(signal)
    window = get_window(window_type, n)
    windowed = signal * window

    # Window energy correction factor
    win_scale = np.sum(window) / n if n > 0 else 1.0
    if win_scale < 1e-6:
        win_scale = 1.0

    fft_result = np.fft.rfft(windowed)
    magnitude = np.abs(fft_result) / (n * win_scale)

    if len(magnitude) > 2:
        magnitude[1:-1] *= 2.0

    frequencies = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    return frequencies.astype(np.float32), magnitude.astype(np.float32)


def compute_spectrum_db(magnitude, ref_val=None, min_db=-100.0):
    """
    Convert linear magnitude to dBFS (decibels full scale).
    """
    if magnitude is None or len(magnitude) == 0:
        return np.array([], dtype=np.float32)

    if ref_val is None:
        ref_val = float(np.max(magnitude))
    if ref_val <= 1e-12:
        ref_val = 1.0

    db = 20.0 * np.log10(np.maximum(magnitude, 1e-12) / ref_val)
    return np.maximum(db, min_db).astype(np.float32)


def refine_peak_frequency(frequencies, magnitude, bin_index):
    """
    Parabolic peak interpolation in log-magnitude space.
    Substantially improves peak frequency precision beyond FFT bin resolution.
    """
    if bin_index <= 0 or bin_index >= len(magnitude) - 1:
        return float(frequencies[bin_index])

    log_m = np.log(np.maximum(magnitude, 1e-12))
    y0 = log_m[bin_index - 1]
    y1 = log_m[bin_index]
    y2 = log_m[bin_index + 1]

    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(frequencies[bin_index])

    delta = 0.5 * (y0 - y2) / denom
    # Bound delta to +/- 0.5 bin
    delta = np.clip(delta, -0.5, 0.5)

    df = frequencies[1] - frequencies[0]
    refined_freq = frequencies[bin_index] + delta * df
    return float(refined_freq)