import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, iirnotch, filtfilt


def remove_dc(signal):
    """
    Remove the DC component from the audio signal.
    """
    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) == 0:
        return signal

    return signal - np.mean(signal)


def bandpass_filter(
    signal,
    samplerate=44100,
    lowcut=20.0,
    highcut=3000.0,
    order=6
):
    """
    Band-pass filter optimized for acoustic propeller analysis.

    Default range:
        20 Hz - 3000 Hz

    The lower cutoff is intentionally low so that
    lower-RPM BPF signals are not removed.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) < 20:
        return signal

    nyquist = samplerate / 2.0

    low = max(lowcut, 1.0)
    high = min(highcut, nyquist * 0.95)

    if low >= high:
        return signal

    sos = butter(
        order,
        [low, high],
        btype="bandpass",
        fs=samplerate,
        output="sos"
    )

    try:
        return sosfiltfilt(sos, signal).astype(np.float32)
    except ValueError:
        return sosfilt(sos, signal).astype(np.float32)


def mains_notch_filter(
    signal,
    samplerate=44100,
    frequency=60.0,
    quality_factor=30.0
):
    """
    Reduce 60 Hz electrical/mains interference.

    Useful for reducing hum from:
        - laptop chargers
        - power adapters
        - electrical wiring
    """

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) < 20:
        return signal

    if frequency >= samplerate / 2:
        return signal

    b, a = iirnotch(
        w0=frequency,
        Q=quality_factor,
        fs=samplerate
    )

    try:
        return filtfilt(b, a, signal).astype(np.float32)
    except ValueError:
        return signal


def normalize_audio(signal, target_peak=0.95):
    """
    Normalize audio without changing its waveform shape.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) == 0:
        return signal

    peak = np.max(np.abs(signal))

    if peak < 1e-10:
        return signal

    scale = target_peak / peak

    return (signal * scale).astype(np.float32)


def rms_level(signal):
    """
    Calculate RMS signal level.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) == 0:
        return 0.0

    return float(np.sqrt(np.mean(signal ** 2)))


def peak_level(signal):
    """
    Calculate peak amplitude.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) == 0:
        return 0.0

    return float(np.max(np.abs(signal)))


def process_filter_chain(
    signal,
    samplerate=44100,
    lowcut=20.0,
    highcut=3000.0,
    notch_frequency=60.0
):
    """
    Complete basic filtering chain:

        DC removal
            ↓
        60 Hz notch
            ↓
        Band-pass
    """

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) == 0:
        return signal

    # 1. Remove DC offset
    signal = remove_dc(signal)

    # 2. Remove electrical 60 Hz hum
    signal = mains_notch_filter(
        signal,
        samplerate=samplerate,
        frequency=notch_frequency
    )

    # 3. Keep the acoustic frequency range
    signal = bandpass_filter(
        signal,
        samplerate=samplerate,
        lowcut=lowcut,
        highcut=highcut
    )

    return signal.astype(np.float32)