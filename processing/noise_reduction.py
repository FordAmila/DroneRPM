import numpy as np


def normalize_signal(signal):
    """
    Normalizes audio signal to peak amplitude of 1.0.
    """
    if signal is None or len(signal) == 0:
        return signal

    maximum = float(np.max(np.abs(signal)))
    if maximum < 1e-12:
        return signal

    return (signal / maximum).astype(np.float32)


class NoiseProfile:
    """
    Maintains a learned baseline of ambient acoustic background noise.
    Used for noise profiling, background noise subtraction, and SNR estimation.
    """

    def __init__(self, num_bins=None):
        self.num_bins = num_bins
        self.noise_magnitude = None
        self.is_calibrated = False
        self.alpha_track = 0.05

    def calibrate(self, magnitude_spectrum):
        """
        Calibrate using captured ambient noise magnitude.
        """
        if magnitude_spectrum is None or len(magnitude_spectrum) == 0:
            return

        self.noise_magnitude = np.copy(magnitude_spectrum).astype(np.float32)
        self.num_bins = len(magnitude_spectrum)
        self.is_calibrated = True

    def reset(self):
        """
        Clear learned noise profile.
        """
        self.noise_magnitude = None
        self.is_calibrated = False

    def update_adaptive(self, current_magnitude, learning_rate=0.03):
        """
        Gradually track the stationary background noise floor.
        """
        if current_magnitude is None or len(current_magnitude) == 0:
            return

        if self.noise_magnitude is None or len(self.noise_magnitude) != len(current_magnitude):
            # Initialize with median-smoothed baseline
            self.noise_magnitude = np.median(current_magnitude) * np.ones_like(current_magnitude, dtype=np.float32)
            self.num_bins = len(current_magnitude)
            return

        # Adaptive minimum statistics tracking:
        # If current power is lower than estimated noise, adapt quickly.
        # If higher, adapt slowly to avoid learning drone propeller sound as noise.
        lower_mask = current_magnitude < self.noise_magnitude
        fast_lr = min(0.2, learning_rate * 3.0)
        slow_lr = learning_rate * 0.2

        rates = np.where(lower_mask, fast_lr, slow_lr).astype(np.float32)
        self.noise_magnitude = (1.0 - rates) * self.noise_magnitude + rates * current_magnitude


def spectral_subtraction(
    signal,
    strength=1.0,
    noise_profile=None,
    spectral_floor=0.05
):
    """
    Soft generalized spectral subtraction with frequency smoothing and spectral floor.
    Eliminates musical noise (chirps/artifacts) while attenuating broadband background hiss.

    Parameters
    ----------
    signal : numpy.ndarray
        Time-domain input audio.
    strength : float
        Noise reduction aggressiveness (0.0 = bypass, 1.0 = standard, 2.0 = aggressive).
    noise_profile : NoiseProfile, optional
        Pre-calibrated or adaptive noise profile.
    spectral_floor : float
        Minimum spectral gain floor (prevents musical noise).

    Returns
    -------
    numpy.ndarray
        Cleaned time-domain audio.
    """
    if signal is None or len(signal) == 0 or strength <= 0.0:
        return signal

    spectrum = np.fft.rfft(signal)
    magnitude = np.abs(spectrum)

    max_mag = np.max(magnitude)
    if max_mag < 1e-12:
        return signal

    # Determine noise baseline
    if noise_profile is not None and noise_profile.noise_magnitude is not None and len(noise_profile.noise_magnitude) == len(magnitude):
        noise_est = noise_profile.noise_magnitude
    else:
        # Robust estimate via median filter
        noise_est = np.median(magnitude) * np.ones_like(magnitude)

    # Over-subtraction factor: scales with user strength
    alpha = 1.2 + 0.8 * float(strength)
    floor = max(0.01, min(0.25, spectral_floor))

    subtracted = magnitude - (alpha * noise_est)
    gain = np.maximum(subtracted / (magnitude + 1e-12), floor)

    # Smooth the spectral gain along frequency to prevent phase jitter & flutter
    kernel_size = 5
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    gain_smoothed = np.convolve(gain, kernel, mode="same")
    gain_smoothed = np.clip(gain_smoothed, floor, 1.0)

    # Reconstruct with original phase
    cleaned_spectrum = spectrum * gain_smoothed
    cleaned = np.fft.irfft(cleaned_spectrum, n=len(signal))

    return cleaned.astype(np.float32)


def wiener_filter(signal, strength=1.0, noise_profile=None):
    """
    Optimal Wiener filter denoising.
    Attenuates spectral bins based on estimated a priori SNR.
    """
    if signal is None or len(signal) == 0 or strength <= 0.0:
        return signal

    spectrum = np.fft.rfft(signal)
    magnitude = np.abs(spectrum)
    power = magnitude ** 2

    if noise_profile is not None and noise_profile.noise_magnitude is not None and len(noise_profile.noise_magnitude) == len(magnitude):
        noise_power = (noise_profile.noise_magnitude * strength) ** 2
    else:
        med = np.median(magnitude)
        noise_power = ((med * 1.3 * strength) ** 2) * np.ones_like(power)

    # Posterior SNR
    snr_post = np.maximum(power / (noise_power + 1e-12), 1e-6)
    # A priori SNR estimation (Ephraim-Malah approximation)
    snr_prior = np.maximum(snr_post - 1.0, 1e-6)

    # Wiener gain
    gain = snr_prior / (1.0 + snr_prior)
    gain = np.clip(gain, 0.04, 1.0)

    # Reconstruct
    cleaned_spec = spectrum * gain
    cleaned = np.fft.irfft(cleaned_spec, n=len(signal))
    return cleaned.astype(np.float32)


def spectral_noise_reduction(signal, strength=1.0, noise_profile=None, method="spectral_subtraction"):
    """
    Unified noise reduction interface for DroneRPM.
    Fully compatible with existing callers and tests.
    """
    if signal is None or len(signal) == 0 or strength <= 0.0:
        return signal

    if method == "wiener":
        return wiener_filter(signal, strength=strength, noise_profile=noise_profile)
    elif method == "raw" or method == "bypass":
        return signal
    else:
        # Default: high-fidelity smoothed spectral subtraction
        return spectral_subtraction(signal, strength=strength, noise_profile=noise_profile)


class AdaptiveNoiseSuppressor:
    """
    High-level noise cancellation controller used by the Dashboard.
    Maintains ambient calibration, mode selection, and audio cleaning.
    """

    def __init__(self):
        self.profile = NoiseProfile()
        self.mode = "spectral_subtraction"  # "spectral_subtraction", "wiener", "bypass"
        self.strength = 0.8
        self.is_calibrating = False
        self._calib_frames = []

    def set_mode(self, mode):
        self.mode = mode

    def set_strength(self, strength):
        self.strength = float(strength)

    def start_calibration(self):
        self._calib_frames = []
        self.is_calibrating = True

    def add_calibration_frame(self, audio):
        if audio is None or len(audio) == 0:
            return
        spec = np.abs(np.fft.rfft(audio))
        self._calib_frames.append(spec)
        # 15 frames @ ~40ms = ~600ms ambient noise profile
        if len(self._calib_frames) >= 15:
            avg_mag = np.mean(self._calib_frames, axis=0)
            self.profile.calibrate(avg_mag)
            self.is_calibrating = False
            self._calib_frames = []
            return True
        return False

    def reset_profile(self):
        self.profile.reset()
        self.is_calibrating = False
        self._calib_frames = []

    def process(self, audio):
        """
        Process incoming audio block with the active noise reduction algorithm.
        """
        if audio is None or len(audio) == 0:
            return audio

        if self.is_calibrating:
            done = self.add_calibration_frame(audio)
            # While calibrating, pass through
            return audio

        if self.mode == "bypass":
            return audio

        # Update adaptive floor slowly if not explicitly calibrated
        if not self.profile.is_calibrated:
            spec = np.abs(np.fft.rfft(audio))
            self.profile.update_adaptive(spec)

        return spectral_noise_reduction(
            audio,
            strength=self.strength,
            noise_profile=self.profile,
            method=self.mode
        )