import numpy as np
from collections import deque

from processing.filtering import process_filter_chain, rms_level, peak_level
from processing.fft_analysis import get_spectrum
from processing.noise_reduction import (
    estimate_noise_spectrum,
    spectral_noise_reduction,
)

from detection.peak_detection import detect_peaks
from detection.bpf_detection import detect_bpf

from estimation.rpm_calculation import (
    calculate_rpm,
    RPMSmoother,
)

from estimation.confidence import (
    calculate_confidence,
    ConfidenceTracker,
)


class DroneRPMProcessor:
    """
    Complete acoustic Drone RPM processing pipeline.

    Microphone
        ↓
    Filtering
        ↓
    FFT
        ↓
    Peak Detection
        ↓
    BPF Detection
        ↓
    RPM Calculation
        ↓
    Confidence
    """

    def __init__(
        self,
        samplerate=44100,
        blade_count=2,
        min_rpm=1000,
        max_rpm=20000,
        n_fft=16384,
    ):

        self.samplerate = samplerate
        self.blade_count = blade_count

        self.min_rpm = min_rpm
        self.max_rpm = max_rpm

        self.n_fft = n_fft

        # -------------------------------------------------
        # Smoothing
        # -------------------------------------------------

        self.rpm_smoother = RPMSmoother(
            alpha=0.30,
            max_jump_percent=25.0
        )

        self.confidence_tracker = ConfidenceTracker(
            alpha=0.25
        )

        self.previous_rpm = None
        self.noise_profile = None
        self.noise_reduction_enabled = True
        self.noise_reduction_strength = 1.0
        self.minimum_confidence = 40.0
        self.last_valid_rpm = None
        self.last_valid_bpf = None
        self.valid_detection_count = 0
        self.rejected_detection_count = 0
        self.rpm_history = deque(maxlen=300)

    def reset(self):
        """
        Reset temporal processing history.
        """

        self.rpm_smoother.reset()
        self.confidence_tracker.reset()

        self.previous_rpm = None
        self.last_valid_rpm = None
        self.last_valid_bpf = None
        self.valid_detection_count = 0
        self.rejected_detection_count = 0
        self.rpm_history.clear()

    def calibrate_noise(self, audio):
        """Create a spectral noise profile from motor-off microphone audio."""
        profile = estimate_noise_spectrum(
            audio,
            samplerate=self.samplerate,
            n_fft=self.n_fft
        )
        if profile is None:
            return False
        self.noise_profile = profile
        return True

    def reset_noise_profile(self):
        self.noise_profile = None

    def set_noise_reduction(self, enabled, strength=1.0):
        self.noise_reduction_enabled = bool(enabled)
        self.noise_reduction_strength = float(
            np.clip(strength, 0.0, 2.0)
        )

    def process(self, audio):
        """
        Process one block of microphone audio.

        Returns a dictionary containing:

            waveform
            frequencies
            magnitude
            db
            peaks
            BPF
            RPM
            confidence
            harmonic information
        """

        audio = np.asarray(
            audio,
            dtype=np.float32
        )

        if len(audio) == 0:

            return self.empty_result()

        # -------------------------------------------------
        # 1. Filtering
        # -------------------------------------------------

        filtered = process_filter_chain(
            audio,
            samplerate=self.samplerate,
            lowcut=20.0,
            highcut=3000.0,
            notch_frequency=60.0
        )

        raw_rms = rms_level(audio)
        raw_peak = peak_level(audio)
        clipping = bool(raw_peak >= 0.99)

        analysis_signal = filtered
        if (
            self.noise_reduction_enabled
            and self.noise_profile is not None
            and len(filtered) >= self.n_fft
        ):
            analysis_signal = spectral_noise_reduction(
                filtered,
                noise_profile=self.noise_profile,
                n_fft=self.n_fft,
                reduction_strength=self.noise_reduction_strength
            )

        # -------------------------------------------------
        # 2. FFT
        # -------------------------------------------------

        frequencies, magnitude, db = get_spectrum(
            analysis_signal,
            samplerate=self.samplerate,
            n_fft=self.n_fft,
            min_frequency=20.0,
            max_frequency=3000.0
        )

        if len(frequencies) == 0:

            return self.empty_result(
                waveform=filtered,
                rms_db=None
            )

        noise_profile_spectrum = None
        snr_db = None
        if self.noise_profile is not None:
            freq_bins = np.fft.rfftfreq(
                self.n_fft,
                d=1.0 / self.samplerate
            )
            mask = (
                (freq_bins >= 20.0) &
                (freq_bins <= 3000.0)
            )
            noise_profile_spectrum = self.noise_profile[mask]
            if (
                len(noise_profile_spectrum) == len(magnitude)
                and len(noise_profile_spectrum) > 0
            ):
                signal_peak = float(np.max(magnitude))
                noise_floor = float(
                    np.percentile(noise_profile_spectrum, 50)
                )
                if noise_floor > 1e-12:
                    snr_db = float(
                        20.0 * np.log10(
                            max(signal_peak, 1e-12) /
                            noise_floor
                        )
                    )

        # -------------------------------------------------
        # 3. Peak detection
        # -------------------------------------------------

        peaks = detect_peaks(
            frequencies,
            magnitude,
            min_frequency=20.0,
            max_frequency=3000.0,
            prominence_ratio=0.03,
            distance_hz=10.0,
            max_peaks=50
        )

        # -------------------------------------------------
        # 4. BPF detection
        # -------------------------------------------------

        bpf_result = detect_bpf(
            frequencies,
            magnitude,
            min_rpm=self.min_rpm,
            max_rpm=self.max_rpm,
            blade_count=self.blade_count,
            prominence_ratio=0.03,
            max_harmonic=6
        )

        if bpf_result is None:

            confidence = self.confidence_tracker.update(
                0.0
            )
            self.rejected_detection_count += 1

            return {
                "waveform": filtered,
                "frequencies": frequencies,
                "magnitude": magnitude,
                "db": db,
                "peaks": peaks,
                "bpf": None,
                "rpm": None,
                "raw_rpm": None,
                "confidence": confidence,
                "harmonic_score": 0.0,
                "detected_harmonics": 0,
                "harmonics": [],
                "bpf_score": 0.0,
                "prominence_score": 0.0,
                "snr_db": snr_db,
                "rms": raw_rms,
                "peak": raw_peak,
                "clipping": clipping,
                "noise_calibrated": self.noise_profile is not None,
                "noise_profile": noise_profile_spectrum,
                "detection_status": "NO SIGNAL",
                "rejection_reason": "No valid harmonic BPF candidate",
                "candidates": [],
                "average_rpm": self.average_rpm(),
                "last_valid_rpm": self.last_valid_rpm,
                "last_valid_bpf": self.last_valid_bpf,
            }

        # -------------------------------------------------
        # 5. RPM
        # -------------------------------------------------

        raw_rpm = calculate_rpm(
            bpf_result["bpf"],
            blade_count=self.blade_count,
            min_rpm=self.min_rpm,
            max_rpm=self.max_rpm
        )

        # -------------------------------------------------
        # 6. Smooth RPM
        # -------------------------------------------------

        smooth_rpm = self.rpm_smoother.update(
            raw_rpm
        )

        # -------------------------------------------------
        # 7. Confidence
        # -------------------------------------------------

        raw_confidence = calculate_confidence(
            bpf_score=bpf_result["score"],
            harmonic_score=bpf_result[
                "harmonic_score"
            ],
            prominence_score=bpf_result[
                "prominence_score"
            ],
            snr_db=snr_db,
            detected_harmonics=bpf_result[
                "detected_harmonics"
            ],
            current_rpm=raw_rpm,
            previous_rpm=self.previous_rpm
        )

        confidence = (
            self.confidence_tracker.update(
                raw_confidence
            )
        )

        self.previous_rpm = raw_rpm

        if confidence < self.minimum_confidence:
            detection_status = "LOW CONFIDENCE"
            valid_rpm = None
            valid_bpf = None
        else:
            detection_status = "VALID"
            valid_rpm = smooth_rpm
            valid_bpf = bpf_result["bpf"]
            self.last_valid_rpm = float(smooth_rpm)
            self.last_valid_bpf = float(bpf_result["bpf"])
            self.valid_detection_count += 1
            self.rpm_history.append(float(smooth_rpm))

        return {
            "waveform": filtered,

            "frequencies": frequencies,

            "magnitude": magnitude,

            "db": db,

            "peaks": peaks,

            "bpf": valid_bpf,

            "rpm": valid_rpm,

            "raw_rpm": raw_rpm,

            "confidence": confidence,

            "harmonic_score": bpf_result[
                "harmonic_score"
            ],

            "detected_harmonics":
                bpf_result[
                    "detected_harmonics"
                ],

            "harmonics":
                bpf_result[
                    "harmonics"
                ],

            "bpf_score":
                bpf_result[
                    "score"
                ],

            "prominence_score":
                bpf_result[
                    "prominence_score"
                ],
            "snr_db": snr_db,
            "rms": raw_rms,
            "peak": raw_peak,
            "clipping": clipping,
            "noise_calibrated": self.noise_profile is not None,
            "noise_profile": noise_profile_spectrum,
            "detection_status": detection_status,
            "rejection_reason": bpf_result.get("rejection_reason"),
            "candidates": bpf_result.get("candidates", []),
            "average_rpm": self.average_rpm(),
            "last_valid_rpm": self.last_valid_rpm,
            "last_valid_bpf": self.last_valid_bpf,
        }

    def empty_result(
        self,
        waveform=None,
        rms_db=None
    ):
        """
        Return a consistent empty result.
        """

        if waveform is None:

            waveform = np.array(
                [],
                dtype=np.float32
            )

        return {
            "waveform": waveform,
            "frequencies": np.array([]),
            "magnitude": np.array([]),
            "db": np.array([]),
            "peaks": [],
            "bpf": None,
            "rpm": None,
            "raw_rpm": None,
            "confidence": 0.0,
            "harmonic_score": 0.0,
            "detected_harmonics": 0,
            "harmonics": [],
            "bpf_score": 0.0,
            "prominence_score": 0.0,
            "snr_db": rms_db,
            "rms": float(rms_level(waveform)) if len(waveform) else 0.0,
            "peak": float(peak_level(waveform)) if len(waveform) else 0.0,
            "clipping": bool(len(waveform) and peak_level(waveform) >= 0.99),
            "noise_calibrated": self.noise_profile is not None,
            "noise_profile": None,
            "detection_status": "NO SIGNAL",
            "rejection_reason": "Insufficient audio for FFT",
            "candidates": [],
            "average_rpm": self.average_rpm(),
            "last_valid_rpm": self.last_valid_rpm,
            "last_valid_bpf": self.last_valid_bpf,
        }

    def average_rpm(self):
        if not self.rpm_history:
            return None
        return float(np.mean(np.asarray(list(self.rpm_history), dtype=np.float64)))