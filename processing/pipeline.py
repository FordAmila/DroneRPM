import numpy as np

from processing.filtering import process_filter_chain
from processing.fft_analysis import get_spectrum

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

    def reset(self):
        """
        Reset temporal processing history.
        """

        self.rpm_smoother.reset()
        self.confidence_tracker.reset()

        self.previous_rpm = None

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

        # -------------------------------------------------
        # 2. FFT
        # -------------------------------------------------

        frequencies, magnitude, db = get_spectrum(
            filtered,
            samplerate=self.samplerate,
            n_fft=self.n_fft,
            min_frequency=20.0,
            max_frequency=3000.0
        )

        if len(frequencies) == 0:

            return self.empty_result(
                waveform=filtered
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
            snr_db=None,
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

        return {
            "waveform": filtered,

            "frequencies": frequencies,

            "magnitude": magnitude,

            "db": db,

            "peaks": peaks,

            "bpf": bpf_result[
                "bpf"
            ],

            "rpm": smooth_rpm,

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
        }

    def empty_result(
        self,
        waveform=None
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
        }