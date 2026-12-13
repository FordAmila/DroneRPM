#test_clean.py
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from processing.fft_analysis import compute_fft
from detection.bpf_detection import detect_bpf
from estimation.rpm_calculation import calculate_rpm


def main():

    sample_rate = 44100
    duration = 1.0

    t = np.arange(
        0,
        duration,
        1 / sample_rate
    )

    # Simulate a 2-blade propeller.
    # 200 Hz BPF = 6000 RPM.
    signal = (
        np.sin(2 * np.pi * 200 * t)
        + 0.5 * np.sin(2 * np.pi * 400 * t)
        + 0.3 * np.sin(2 * np.pi * 600 * t)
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
        blade_count=2
    )

    if detection:

        bpf = detection["bpf"]

        rpm = calculate_rpm(
            bpf,
            2
        )

        print(
            f"Detected BPF: {bpf:.2f} Hz"
        )

        print(
            f"Estimated RPM: {rpm:.2f}"
        )

    else:

        print("BPF not detected")


if __name__ == "__main__":
    main()