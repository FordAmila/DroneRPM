import numpy as np


def clamp(
    value,
    minimum=0.0,
    maximum=1.0
):
    """Limit a value to a specified range."""

    return float(
        np.clip(
            value,
            minimum,
            maximum
        )
    )


def normalize_snr(
    snr_db,
    minimum_db=0.0,
    maximum_db=30.0
):
    """
    Convert SNR in dB to a 0-1 score.

    0 dB  -> 0
    30 dB -> 1
    """

    if snr_db is None:
        return 0.0

    try:
        snr_db = float(snr_db)
    except (TypeError, ValueError):
        return 0.0

    if maximum_db <= minimum_db:
        return 0.0

    score = (
        snr_db - minimum_db
    ) / (
        maximum_db - minimum_db
    )

    return clamp(score)


def normalize_harmonic_count(
    detected_harmonics,
    maximum_harmonics=6
):
    """
    Convert number of detected harmonics to 0-1.
    """

    if maximum_harmonics <= 0:
        return 0.0

    try:
        detected_harmonics = int(
            detected_harmonics
        )
    except (TypeError, ValueError):
        return 0.0

    return clamp(
        detected_harmonics /
        maximum_harmonics
    )


def calculate_temporal_stability(
    current_rpm,
    previous_rpm,
    tolerance_percent=10.0
):
    """
    Measure how stable the current RPM is
    relative to the previous estimate.

    Returns:
        1.0 = very stable
        0.0 = large change
    """

    if current_rpm is None:
        return 0.0

    if previous_rpm is None:
        return 0.5

    try:
        current_rpm = float(
            current_rpm
        )

        previous_rpm = float(
            previous_rpm
        )

    except (TypeError, ValueError):
        return 0.0

    if previous_rpm <= 0:
        return 0.5

    percent_change = (
        abs(
            current_rpm -
            previous_rpm
        )
        /
        previous_rpm
        *
        100.0
    )

    if tolerance_percent <= 0:
        return 0.0

    stability = (
        1.0 -
        percent_change /
        tolerance_percent
    )

    return clamp(
        stability
    )


def calculate_confidence(
    bpf_score=0.0,
    harmonic_score=0.0,
    prominence_score=0.0,
    snr_db=None,
    detected_harmonics=0,
    current_rpm=None,
    previous_rpm=None
):
    """
    Calculate an overall RPM confidence score.

    Evidence used:

        BPF score
        Harmonic consistency
        Peak prominence
        SNR
        Number of harmonics
        Temporal stability

    Returns a percentage from 0 to 100.
    """

    bpf_score = clamp(
        bpf_score
    )

    harmonic_score = clamp(
        harmonic_score
    )

    prominence_score = clamp(
        prominence_score
    )

    snr_score = normalize_snr(
        snr_db
    )

    harmonic_count_score = (
        normalize_harmonic_count(
            detected_harmonics
        )
    )

    temporal_score = (
        calculate_temporal_stability(
            current_rpm,
            previous_rpm
        )
    )

    # ---------------------------------------------------------
    # Weighted confidence model
    # ---------------------------------------------------------
    #
    # Harmonic structure receives the largest contribution
    # because a propeller should produce a related harmonic
    # pattern.
    #
    # ---------------------------------------------------------

    score = (
        0.25 * bpf_score +
        0.25 * harmonic_score +
        0.15 * prominence_score +
        0.15 * snr_score +
        0.10 * harmonic_count_score +
        0.10 * temporal_score
    )

    return float(
        clamp(score) * 100.0
    )


def confidence_label(
    confidence
):
    """
    Convert confidence percentage into
    a descriptive signal-quality label.

    This is a descriptive status, not a
    statistical probability.
    """

    if confidence is None:
        return "NO SIGNAL"

    confidence = float(
        confidence
    )

    if confidence >= 80:
        return "HIGH"

    if confidence >= 60:
        return "GOOD"

    if confidence >= 40:
        return "MODERATE"

    if confidence >= 20:
        return "LOW"

    return "VERY LOW"


def confidence_color_level(
    confidence
):
    """
    Return a simple numeric display level.

    3 = high
    2 = good
    1 = low
    0 = very low
    """

    if confidence is None:
        return 0

    confidence = float(
        confidence
    )

    if confidence >= 80:
        return 3

    if confidence >= 60:
        return 2

    if confidence >= 40:
        return 1

    return 0


class ConfidenceTracker:
    """
    Maintain a smoothed confidence value
    across consecutive analysis frames.
    """

    def __init__(
        self,
        alpha=0.25
    ):

        self.alpha = float(
            np.clip(
                alpha,
                0.01,
                1.0
            )
        )

        self.previous = None

    def reset(self):
        """Reset the confidence history."""

        self.previous = None

    def update(
        self,
        confidence
    ):
        """
        Apply exponential smoothing to confidence.
        """

        if confidence is None:
            return (
                self.previous
                if self.previous is not None
                else 0.0
            )

        confidence = float(
            np.clip(
                confidence,
                0.0,
                100.0
            )
        )

        if self.previous is None:

            self.previous = confidence

            return confidence

        smoothed = (
            self.alpha * confidence
            +
            (1.0 - self.alpha)
            *
            self.previous
        )

        self.previous = float(
            smoothed
        )

        return self.previous


def signal_quality(
    snr_db,
    confidence
):
    """
    Produce a simple overall signal-quality description.
    """

    if snr_db is None:
        return "UNKNOWN"

    snr_db = float(
        snr_db
    )

    confidence = float(
        confidence
        if confidence is not None
        else 0.0
    )

    if snr_db >= 20 and confidence >= 80:
        return "EXCELLENT"

    if snr_db >= 12 and confidence >= 60:
        return "GOOD"

    if snr_db >= 6 and confidence >= 40:
        return "FAIR"

    return "POOR"