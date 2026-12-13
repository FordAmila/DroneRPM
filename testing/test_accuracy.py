#test_accuracy.py
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from processing.fft_analysis import compute_fft

from detection.bpf_detection import detect_bpf

from estimation.rpm_calculation import calculate_rpm


def test_rpm(
    actual_rpm,
    blades=2
):

    sample_rate = 44100
    duration = 1.0

    t = np.arange(
        0,
        duration,
        1 / sample_rate
    )

    bpf = (
        actual_rpm *
        blades /
        60
    )

    signal = (
        np.sin(
            2 * np.pi *
            bpf *
            t
        )
        +
        0.4 *
        np.sin(
            2 * np.pi *
            bpf * 2 *
            t
        )
    )

    frequencies, magnitude = compute_fft(
        signal,
        sample_rate
    )

    detection = detect_bpf(
        frequencies,
        magnitude,
        min_rpm=1000,
        max_rpm=20000,
        blade_count=blades
    )

    if detection is None:

        return None

    estimated = calculate_rpm(
        detection["bpf"],
        blades
    )

    error = abs(
        estimated - actual_rpm
    )

    percentage_error = (
        error /
        actual_rpm
    ) * 100

    return estimated, percentage_error


def main():

    test_values = [
        3000,
        4000,
        5000,
        6000,
        7000,
        8000,
        9000,
        10000
    ]

    print(
        "Actual RPM | Estimated RPM | Error"
    )

    print(
        "------------------------------------"
    )

    for actual in test_values:

        result = test_rpm(
            actual
        )

        if result is None:

            print(
                f"{actual:10} | Detection failed"
            )

        else:

            estimated, error = result

            print(
                f"{actual:10} | "
                f"{estimated:13.0f} | "
                f"{error:.2f}%"
            )


if __name__ == "__main__":
    main()