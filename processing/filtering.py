import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, iirnotch, filtfilt, lfilter


def bandpass_filter(
    signal,
    sample_rate,
    low_cut=80,
    high_cut=3000,
    order=4,
    zero_phase=False
):
    """
    Bandpass filter to isolate drone blade passing frequencies.

    Parameters
    ----------
    signal : numpy.ndarray
        Input audio array.
    sample_rate : int
        Audio sampling rate in Hz.
    low_cut : float
        Lower cutoff frequency in Hz.
    high_cut : float
        Upper cutoff frequency in Hz.
    order : int
        Filter order.
    zero_phase : bool
        If True, applies forward-backward filtering to eliminate phase distortion.

    Returns
    -------
    numpy.ndarray
        Filtered audio signal.
    """
    if signal is None or len(signal) == 0:
        return signal

    signal = np.asarray(signal, dtype=np.float32)
    if sample_rate <= 0:
        return signal

    nyquist = sample_rate / 2.0

    low = max(1.0, float(low_cut)) / nyquist
    high = min(float(high_cut), nyquist * (1.0 - 1e-6)) / nyquist

    if low >= high or low <= 0 or high >= 1:
        return signal

    try:
        sos = butter(
            order,
            [low, high],
            btype="bandpass",
            output="sos"
        )

        if zero_phase:
            try:
                return sosfiltfilt(sos, signal).astype(np.float32)
            except ValueError:
                pass
        return sosfilt(sos, signal).astype(np.float32)
    except Exception:
        return signal


def notch_filter(signal, sample_rate, notch_freq, q=30.0):
    """
    Notch filter to reject specific interference frequencies (e.g. mains hum).
    """
    if signal is None or len(signal) == 0:
        return signal

    if sample_rate <= 0:
        return signal

    nyquist = sample_rate / 2.0
    if notch_freq <= 0 or notch_freq >= nyquist:
        return signal

    try:
        b, a = iirnotch(notch_freq, q, sample_rate)
        try:
            return filtfilt(b, a, signal).astype(np.float32)
        except ValueError:
            return lfilter(b, a, signal).astype(np.float32)
    except Exception:
        return signal


def mains_notch_filter(signal, sample_rate, mains_freq=50.0, num_harmonics=3, q=30.0):
    """
    Notch filter to remove mains power hum and its harmonics (e.g. 50/100/150 Hz or 60/120/180 Hz).
    """
    if signal is None or len(signal) == 0:
        return signal

    filtered = np.asarray(signal, dtype=np.float32)
    nyquist = sample_rate / 2.0

    for h in range(1, num_harmonics + 1):
        target = mains_freq * h
        if target < nyquist - 10:
            filtered = notch_filter(filtered, sample_rate, target, q=q)

    return filtered


def highpass_filter(signal, sample_rate, cutoff=40.0, order=3):
    """
    Highpass filter to eliminate DC offset and low-frequency wind buffeting.
    """
    if signal is None or len(signal) == 0:
        return signal

    nyquist = sample_rate / 2.0
    norm_cutoff = max(1.0, float(cutoff)) / nyquist
    if norm_cutoff >= 1.0:
        return signal

    try:
        sos = butter(order, norm_cutoff, btype="highpass", output="sos")
        return sosfilt(sos, signal).astype(np.float32)
    except Exception:
        return signal