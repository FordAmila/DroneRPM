import numpy as np

from .peak_detection import detect_peaks
from .harmonic_analysis import (
    harmonic_score,
    harmonic_details,
)


def detect_bpf(
    frequencies,
    magnitude,
    min_rpm=1000,
    max_rpm=20000,
    blade_count=2,
    prominence_ratio=0.03,
    max_harmonic=6,
):
    """
    Detect the Blade Passing Frequency (BPF).

    BPF = RPM / 60 * blade_count

    The detector evaluates candidate frequencies using:
        - Peak amplitude
        - Peak prominence
        - Harmonic structure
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
        return None

    if len(magnitude) == 0:
        return None

    if len(frequencies) != len(magnitude):
        return None

    if blade_count <= 0:
        return None

    if min_rpm <= 0:
        return None

    if max_rpm <= min_rpm:
        return None

    # ---------------------------------------------------------
    # Convert RPM limits into BPF limits
    # ---------------------------------------------------------

    min_bpf = (
        min_rpm *
        blade_count /
        60.0
    )

    max_bpf = (
        max_rpm *
        blade_count /
        60.0
    )

    # ---------------------------------------------------------
    # Detect spectrum peaks
    # ---------------------------------------------------------

    peaks = detect_peaks(
        frequencies,
        magnitude,
        min_frequency=20.0,
        max_frequency=3000.0,
        prominence_ratio=prominence_ratio,
        distance_hz=10.0,
        max_peaks=50
    )

    if not peaks:
        return None

    maximum_magnitude = max(
        peak["magnitude"]
        for peak in peaks
    )

    maximum_prominence = max(
        peak.get(
            "prominence",
            0.0
        )
        for peak in peaks
    )

    if maximum_magnitude <= 0:
        return None

    # ---------------------------------------------------------
    # Evaluate every candidate
    # ---------------------------------------------------------

    candidates = []

    for peak in peaks:

        frequency = peak["frequency"]

        if frequency < min_bpf or frequency > max_bpf:
            continue

        # -----------------------------------------------------
        # Amplitude score
        # -----------------------------------------------------

        amplitude_score = (
            peak["magnitude"] /
            maximum_magnitude
        )

        # -----------------------------------------------------
        # Prominence score
        # -----------------------------------------------------

        if maximum_prominence > 0:

            prominence_score = (
                peak.get(
                    "prominence",
                    0.0
                ) /
                maximum_prominence
            )

        else:

            prominence_score = 0.0

        prominence_score = float(
            np.clip(
                prominence_score,
                0.0,
                1.0
            )
        )

        # -----------------------------------------------------
        # Harmonic score
        # -----------------------------------------------------

        h_score = harmonic_score(
            frequency,
            peaks,
            max_harmonic=max_harmonic
        )

        # -----------------------------------------------------
        # Combined score
        # -----------------------------------------------------
        #
        # Harmonic structure gets the largest weight because
        # it is the strongest evidence that the frequency
        # belongs to the rotating propeller.
        #
        # -----------------------------------------------------

        total_score = (
            0.30 * amplitude_score +
            0.15 * prominence_score +
            0.55 * h_score
        )

        candidates.append({
            "frequency": float(frequency),
            "magnitude": float(
                peak["magnitude"]
            ),
            "prominence": float(
                peak.get(
                    "prominence",
                    0.0
                )
            ),
            "amplitude_score": float(
                amplitude_score
            ),
            "prominence_score": float(
                prominence_score
            ),
            "harmonic_score": float(
                h_score
            ),
            "score": float(
                total_score
            )
        })

    if not candidates:
        return None

    # ---------------------------------------------------------
    # Sort candidates
    # ---------------------------------------------------------

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    if not candidates:
        return None

    best = candidates[0]

    rejection_reason = None

    if (
        len(candidates) > 1
        and (best["score"] - candidates[1]["score"]) < 0.08
    ):
        rejection_reason = "Ambiguous competing BPF candidates"
        return {
            "bpf": None,
            "rpm": None,
            "score": float(best["score"]),
            "candidate_scores": candidates,
            "candidates": candidates,
            "peaks": peaks,
            "detection_status": "AMBIGUOUS",
            "rejection_reason": rejection_reason,
            "harmonic_score": float(best["harmonic_score"]),
            "prominence_score": float(best["prominence_score"]),
            "detected_harmonics": 0,
            "harmonics": [],
            "amplitude_score": float(best["amplitude_score"]),
            "prominence": float(best["prominence"]),
            "magnitude": float(best["magnitude"]),
        }

    # ---------------------------------------------------------
    # Get harmonic information
    # ---------------------------------------------------------

    details = harmonic_details(
        best["frequency"],
        peaks,
        max_harmonic=max_harmonic
    )

    detected_harmonics = sum(
        item["detected"]
        for item in details
    )

    # ---------------------------------------------------------
    # Convert BPF to RPM
    # ---------------------------------------------------------

    estimated_rpm = (
        best["frequency"] *
        60.0 /
        blade_count
    )

    # ---------------------------------------------------------
    # Reject extremely weak candidates
    # ---------------------------------------------------------

    if best["score"] < 0.35:
        rejection_reason = "Candidate score below detection threshold"
        return None

    if detected_harmonics < 2:
        rejection_reason = "Insufficient harmonic structure"
        return None

    return {
        "bpf": float(
            best["frequency"]
        ),

        "rpm": float(
            estimated_rpm
        ),

        "magnitude": float(
            best["magnitude"]
        ),

        "prominence": float(
            best["prominence"]
        ),

        "score": float(
            best["score"]
        ),

        "amplitude_score": float(
            best["amplitude_score"]
        ),

        "prominence_score": float(
            best["prominence_score"]
        ),

        "harmonic_score": float(
            best["harmonic_score"]
        ),

        "detected_harmonics": int(
            detected_harmonics
        ),

        "harmonics": details,

        "peaks": peaks,

        "candidates": candidates,
        "detection_status": "VALID",
        "rejection_reason": rejection_reason
    }


def bpf_to_rpm(
    bpf,
    blade_count=2
):
    """
    Convert BPF to RPM.
    """

    if blade_count <= 0:
        return 0.0

    return float(
        bpf *
        60.0 /
        blade_count
    )


def rpm_to_bpf(
    rpm,
    blade_count=2
):
    """
    Convert RPM to BPF.
    """

    if blade_count <= 0:
        return 0.0

    return float(
        rpm *
        blade_count /
        60.0
    )


def get_harmonic_frequencies(
    bpf,
    max_harmonic=6
):
    """
    Return expected harmonic frequencies.
    """

    if bpf <= 0:
        return []

    return [
        float(
            bpf * harmonic
        )
        for harmonic in range(
            1,
            max_harmonic + 1
        )
    ]