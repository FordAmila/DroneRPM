def harmonic_score(
    candidate_frequency,
    peaks,
    tolerance=0.04
):

    if candidate_frequency <= 0:
        return 0.0

    score = 0.0
    total_weight = 0.0

    if not peaks:
        return 0.0

    maximum_magnitude = max(
        peak["magnitude"]
        for peak in peaks
    )

    if maximum_magnitude <= 0:
        return 0.0

    for harmonic in range(2, 5):

        expected = (
            candidate_frequency *
            harmonic
        )

        if expected > 5000:
            continue

        closest_difference = float("inf")
        closest_magnitude = 0.0

        for peak in peaks:

            difference = abs(
                peak["frequency"] -
                expected
            )

            relative_difference = (
                difference /
                expected
            )

            if relative_difference < closest_difference:

                closest_difference = (
                    relative_difference
                )

                closest_magnitude = (
                    peak["magnitude"]
                )

        weight = 1.0 / harmonic

        total_weight += weight

        if closest_difference <= tolerance:

            score += (
                weight *
                min(
                    1.0,
                    closest_magnitude /
                    maximum_magnitude
                )
            )

    if total_weight == 0:
        return 0.0

    return score / total_weight