import numpy as np
from scipy.ndimage import gaussian_filter1d


def estimate_noise_spectrum(
    noise_signal,
    samplerate=44100,
    n_fft=16384
):
    """
    Estimate the average noise spectrum from a noise-only recording.
    """

    noise_signal = np.asarray(noise_signal, dtype=np.float32)

    if len(noise_signal) < n_fft:
        return None

    window = np.hanning(n_fft)

    spectra = []

    step = n_fft // 2

    for start in range(0, len(noise_signal) - n_fft + 1, step):

        frame = noise_signal[start:start + n_fft]

        spectrum = np.abs(
            np.fft.rfft(frame * window)
        )

        spectra.append(spectrum)

    if not spectra:
        return None

    noise_profile = np.mean(spectra, axis=0)

    return noise_profile


def spectral_noise_reduction(
    signal,
    noise_profile=None,
    n_fft=16384,
    hop_size=None,
    reduction_strength=1.0,
    floor=0.08
):
    """
    Spectral noise reduction using a noise-spectrum estimate.

    Parameters
    ----------
    signal:
        Input audio signal.

    noise_profile:
        Estimated noise magnitude spectrum.

    reduction_strength:
        0.0 = no reduction
        1.0 = normal reduction
        >1.0 = stronger reduction

    floor:
        Minimum spectral gain.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) == 0:
        return signal

    if noise_profile is None:
        return signal

    if hop_size is None:
        hop_size = n_fft // 2

    if len(signal) < n_fft:
        return signal

    window = np.hanning(n_fft)

    output = np.zeros(len(signal), dtype=np.float32)
    normalization = np.zeros(len(signal), dtype=np.float32)

    noise_profile = np.asarray(
        noise_profile,
        dtype=np.float32
    )

    expected_bins = n_fft // 2 + 1

    if len(noise_profile) != expected_bins:
        return signal

    for start in range(
        0,
        len(signal) - n_fft + 1,
        hop_size
    ):

        frame = signal[start:start + n_fft]

        windowed = frame * window

        spectrum = np.fft.rfft(windowed)

        magnitude = np.abs(spectrum)

        phase = np.angle(spectrum)

        # Prevent division by zero
        noise_safe = np.maximum(
            noise_profile,
            1e-10
        )

        # Estimate how much stronger the signal is
        # than the noise.
        ratio = magnitude / noise_safe

        # Spectral gain mask
        gain = 1.0 - (
            reduction_strength /
            np.maximum(ratio, 1.0)
        )

        gain = np.maximum(
            gain,
            floor
        )

        # Smooth the gain mask.
        gain = gaussian_filter1d(
            gain,
            sigma=1.5
        )

        # Reconstruct spectrum.
        cleaned_spectrum = (
            magnitude *
            gain *
            np.exp(1j * phase)
        )

        cleaned_frame = np.fft.irfft(
            cleaned_spectrum,
            n=n_fft
        )

        cleaned_frame *= window

        output[start:start + n_fft] += (
            cleaned_frame.astype(np.float32)
        )

        normalization[start:start + n_fft] += (
            window ** 2
        )

    valid = normalization > 1e-8

    output[valid] /= normalization[valid]

    return output.astype(np.float32)


def spectral_gate(
    signal,
    n_fft=16384,
    threshold_db=8.0,
    floor=0.15
):
    """
    Simple adaptive spectral gate.

    Frequencies significantly below the
    local spectral level are attenuated.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) < n_fft:
        return signal

    hop_size = n_fft // 2

    window = np.hanning(n_fft)

    output = np.zeros_like(signal)

    normalization = np.zeros_like(signal)

    for start in range(
        0,
        len(signal) - n_fft + 1,
        hop_size
    ):

        frame = signal[start:start + n_fft]

        spectrum = np.fft.rfft(
            frame * window
        )

        magnitude = np.abs(spectrum)

        db = 20 * np.log10(
            magnitude + 1e-10
        )

        local_floor = np.percentile(
            db,
            25
        )

        threshold = local_floor + threshold_db

        mask = np.ones_like(magnitude)

        mask[db < threshold] = floor

        # Smooth mask to avoid harsh artifacts.
        mask = gaussian_filter1d(
            mask,
            sigma=2
        )

        filtered_spectrum = (
            spectrum * mask
        )

        filtered_frame = np.fft.irfft(
            filtered_spectrum,
            n=n_fft
        )

        filtered_frame *= window

        output[
            start:start + n_fft
        ] += filtered_frame.astype(np.float32)

        normalization[
            start:start + n_fft
        ] += window ** 2

    valid = normalization > 1e-8

    output[valid] /= normalization[valid]

    return output.astype(np.float32)


def normalize_signal(
    signal,
    target_peak=0.95
):
    """
    Normalize signal amplitude.
    """

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    if len(signal) == 0:
        return signal

    peak = np.max(
        np.abs(signal)
    )

    if peak < 1e-10:
        return signal

    return (
        signal *
        (target_peak / peak)
    ).astype(np.float32)


def calculate_rms(signal):
    """
    Calculate RMS level.
    """

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    if len(signal) == 0:
        return 0.0

    return float(
        np.sqrt(
            np.mean(signal ** 2)
        )
    )


def calculate_snr(
    signal,
    noise
):
    """
    Estimate signal-to-noise ratio in dB.
    """

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    noise = np.asarray(
        noise,
        dtype=np.float32
    )

    if len(signal) == 0 or len(noise) == 0:
        return 0.0

    signal_power = np.mean(
        signal ** 2
    )

    noise_power = np.mean(
        noise ** 2
    )

    if noise_power <= 1e-12:
        return 60.0

    return float(
        10 * np.log10(
            signal_power /
            noise_power
        )
    )