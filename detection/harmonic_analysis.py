import numpy as np


def find_peak_near(
    target_frequency,
    peaks,
    tolerance_ratio=0.04,
    minimum_tolerance_hz=8.0
):
    """
    Find a detected peak near the expected harmonic frequency.
    """

    if not peaks:
        return None

    tolerance = max(
        target_frequency * tolerance_ratio,
        minimum_tolerance_hz
    )

    best_peak = None
    best_error = float("inf")

    for peak in peaks:

        frequency = peak["frequency"]

        error = abs(
            frequency -
            target_frequency
        )

        if error <= tolerance:

            if error < best_error:

                best_error = error
                best_peak = peak

    return best_peak


def harmonic_score(
    fundamental_frequency,
    peaks,
    max_harmonic=6,
    tolerance_ratio=0.04
):
    """
    Calculate how strongly the detected peaks support
    a fundamental frequency.

    Checks:

        1 × BPF
        2 × BPF
        3 × BPF
        4 × BPF
        5 × BPF
        6 × BPF
    """

    if fundamental_frequency <= 0:
        return 0.0

    if not peaks:
        return 0.0

    weights = np.array([
        1.00,
        0.85,
        0.70,
        0.55,
        0.40,
        0.30
    ])

    weights = weights[
        :max_harmonic
    ]

    scores = []

    for harmonic_number in range(
        1,
        max_harmonic + 1
    ):

        expected_frequency = (
            fundamental_frequency *
            harmonic_number
        )

        peak = find_peak_near(
            expected_frequency,
            peaks,
            tolerance_ratio=tolerance_ratio
        )

        if peak is None:

            scores.append(0.0)

            continue

        # -------------------------------------------------
        # Frequency accuracy
        # -------------------------------------------------

        frequency_error = abs(
            peak["frequency"] -
            expected_frequency
        )

        tolerance = max(
            expected_frequency *
            tolerance_ratio,
            8.0
        )

        frequency_score = max(
            0.0,
            1.0 -
            frequency_error /
            tolerance
        )

        # -------------------------------------------------
        # Relative amplitude
        # -------------------------------------------------

        amplitude_score = np.clip(
            peak.get(
                "relative_amplitude",
                0.0
            ),
            0.0,
            1.0
        )

        # -------------------------------------------------
        # Combine
        # -------------------------------------------------

        harmonic_strength = (
            0.7 * frequency_score +
            0.3 * amplitude_score
        )

        scores.append(
            harmonic_strength
        )

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    weights = weights[
        :len(scores)
    ]

    if np.sum(weights) <= 0:
        return 0.0

    return float(
        np.sum(
            scores * weights
        ) /
        np.sum(weights)
    )


def harmonic_details(
    fundamental_frequency,
    peaks,
    max_harmonic=6,
    tolerance_ratio=0.04
):
    """
    Return detailed information about each harmonic.
    """

    results = []

    if fundamental_frequency <= 0:
        return results

    for harmonic_number in range(
        1,
        max_harmonic + 1
    ):

        expected_frequency = (
            fundamental_frequency *
            harmonic_number
        )

        peak = find_peak_near(
            expected_frequency,
            peaks,
            tolerance_ratio=tolerance_ratio
        )

        if peak is None:

            results.append({
                "harmonic": harmonic_number,
                "expected_frequency":
                    float(expected_frequency),
                "detected": False,
                "frequency": None,
                "error": None,
                "strength": 0.0
            })

            continue

        frequency_error = abs(
            peak["frequency"] -
            expected_frequency
        )

        tolerance = max(
            expected_frequency *
            tolerance_ratio,
            8.0
        )

        frequency_score = max(
            0.0,
            1.0 -
            frequency_error /
            tolerance
        )

        amplitude_score = np.clip(
            peak.get(
                "relative_amplitude",
                0.0
            ),
            0.0,
            1.0
        )

        strength = (
            0.7 * frequency_score +
            0.3 * amplitude_score
        )

        results.append({
            "harmonic": harmonic_number,
            "expected_frequency":
                float(expected_frequency),
            "detected": True,
            "frequency":
                float(peak["frequency"]),
            "error":
                float(frequency_error),
            "strength":
                float(strength)
        })

    return results


def count_harmonics(
    fundamental_frequency,
    peaks,
    max_harmonic=6,
    tolerance_ratio=0.04
):
    """
    Count how many harmonics are actually detected.
    """

    details = harmonic_details(
        fundamental_frequency,
        peaks,
        max_harmonic=max_harmonic,
        tolerance_ratio=tolerance_ratio
    )

    return sum(
        item["detected"]
        for item in details
    )


def harmonic_confidence(
    fundamental_frequency,
    peaks,
    max_harmonic=6
):
    """
    Convert harmonic evidence into a percentage.
    """

    score = harmonic_score(
        fundamental_frequency,
        peaks,
        max_harmonic=max_harmonic
    )

    return float(
        np.clip(
            score * 100.0,
            0.0,
            100.0
        )
    )