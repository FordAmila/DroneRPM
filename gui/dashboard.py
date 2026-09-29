import tkinter as tk
from tkinter import ttk

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg
)

from acquisition.microphone import Microphone

from processing.pipeline import DroneRPMProcessor


class DroneRPMDashboard:

    def __init__(
        self,
        root,
        samplerate=44100,
        device=1,
        blade_count=2
    ):

        self.root = root

        self.root.title(
            "DroneRPM-Acoustic"
        )

        self.root.geometry(
            "1200x800"
        )

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        self.samplerate = samplerate
        self.device = device
        self.blade_count = blade_count

        # -------------------------------------------------
        # Microphone
        # -------------------------------------------------

        self.microphone = Microphone(
            samplerate=samplerate,
            blocksize=4096,
            channels=1,
            device=device
        )

        # -------------------------------------------------
        # Processor
        # -------------------------------------------------

        self.processor = DroneRPMProcessor(
            samplerate=samplerate,
            blade_count=blade_count,
            min_rpm=1000,
            max_rpm=20000,
            n_fft=16384
        )

        self.running = False

        # -------------------------------------------------
        # GUI
        # -------------------------------------------------

        self.create_interface()

    # =====================================================
    # GUI
    # =====================================================

    def create_interface(self):

        # -------------------------------------------------
        # Title
        # -------------------------------------------------

        title = tk.Label(
            self.root,
            text="DroneRPM-Acoustic",
            font=(
                "Arial",
                24,
                "bold"
            )
        )

        title.pack(
            pady=10
        )

        subtitle = tk.Label(
            self.root,
            text=(
                "Noise-Resistant Acoustic "
                "Drone Propeller RPM Estimation"
            ),
            font=(
                "Arial",
                11
            )
        )

        subtitle.pack(
            pady=(0, 10)
        )

        # -------------------------------------------------
        # Metrics
        # -------------------------------------------------

        metrics = tk.Frame(
            self.root
        )

        metrics.pack(
            fill="x",
            padx=20,
            pady=10
        )

        self.rpm_label = self.create_metric(
            metrics,
            "RPM",
            "----"
        )

        self.bpf_label = self.create_metric(
            metrics,
            "BPF",
            "--- Hz"
        )

        self.confidence_label = self.create_metric(
            metrics,
            "CONFIDENCE",
            "-- %"
        )

        self.harmonic_label = self.create_metric(
            metrics,
            "HARMONICS",
            "0/6"
        )

        # -------------------------------------------------
        # Status
        # -------------------------------------------------

        status_frame = tk.Frame(
            self.root
        )

        status_frame.pack(
            fill="x",
            padx=20
        )

        self.status_label = tk.Label(
            status_frame,
            text="STOPPED",
            font=(
                "Arial",
                12,
                "bold"
            )
        )

        self.status_label.pack(
            pady=5
        )

        # -------------------------------------------------
        # Start / Stop buttons
        # -------------------------------------------------

        controls = tk.Frame(
            self.root
        )

        controls.pack(
            pady=5
        )

        self.start_button = ttk.Button(
            controls,
            text="START",
            command=self.start
        )

        self.start_button.pack(
            side="left",
            padx=5
        )

        self.stop_button = ttk.Button(
            controls,
            text="STOP",
            command=self.stop,
            state="disabled"
        )

        self.stop_button.pack(
            side="left",
            padx=5
        )

        # -------------------------------------------------
        # Matplotlib figure
        # -------------------------------------------------

        self.figure = plt.Figure(
            figsize=(11, 7),
            dpi=100
        )

        self.ax_waveform = (
            self.figure.add_subplot(311)
        )

        self.ax_spectrum = (
            self.figure.add_subplot(312)
        )

        self.ax_harmonic = (
            self.figure.add_subplot(313)
        )

        self.figure.tight_layout(
            h_pad=3
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=self.root
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

    def create_metric(
        self,
        parent,
        title,
        value
    ):

        frame = tk.Frame(
            parent,
            relief="ridge",
            borderwidth=2
        )

        frame.pack(
            side="left",
            fill="both",
            expand=True,
            padx=5
        )

        title_label = tk.Label(
            frame,
            text=title,
            font=(
                "Arial",
                11,
                "bold"
            )
        )

        title_label.pack(
            pady=(8, 2)
        )

        value_label = tk.Label(
            frame,
            text=value,
            font=(
                "Arial",
                22,
                "bold"
            )
        )

        value_label.pack(
            pady=(2, 8)
        )

        return value_label

    # =====================================================
    # Microphone
    # =====================================================

    def start(self):

        if self.running:
            return

        try:

            self.microphone.clear_queue()

            self.microphone.start()

            self.processor.reset()

            self.running = True

            self.start_button.config(
                state="disabled"
            )

            self.stop_button.config(
                state="normal"
            )

            self.status_label.config(
                text="LISTENING"
            )

            self.update()

        except Exception as error:

            self.status_label.config(
                text=f"ERROR: {error}"
            )

    def stop(self):

        if not self.running:
            return

        self.running = False

        self.microphone.stop()

        self.start_button.config(
            state="normal"
        )

        self.stop_button.config(
            state="disabled"
        )

        self.status_label.config(
            text="STOPPED"
        )

    # =====================================================
    # Processing update
    # =====================================================

    def update(self):

        if not self.running:
            return

        try:

            audio = self.microphone.get_audio()

            if audio is not None:

                result = self.processor.process(
                    audio
                )

                self.update_metrics(
                    result
                )

                self.update_plots(
                    result
                )

        except Exception as error:

            self.status_label.config(
                text=f"PROCESSING ERROR: {error}"
            )

        self.root.after(
            100,
            self.update
        )

    # =====================================================
    # Metrics
    # =====================================================

    def update_metrics(
        self,
        result
    ):

        rpm = result.get(
            "rpm"
        )

        bpf = result.get(
            "bpf"
        )

        confidence = result.get(
            "confidence",
            0
        )

        harmonics = result.get(
            "detected_harmonics",
            0
        )

        if rpm is None:

            self.rpm_label.config(
                text="----"
            )

        else:

            self.rpm_label.config(
                text=f"{rpm:,.0f}"
            )

        if bpf is None:

            self.bpf_label.config(
                text="--- Hz"
            )

        else:

            self.bpf_label.config(
                text=f"{bpf:.1f} Hz"
            )

        self.confidence_label.config(
            text=f"{confidence:.0f}%"
        )

        self.harmonic_label.config(
            text=f"{harmonics}/6"
        )

        if confidence >= 80:

            self.status_label.config(
                text="SIGNAL: HIGH CONFIDENCE"
            )

        elif confidence >= 60:

            self.status_label.config(
                text="SIGNAL: GOOD"
            )

        elif confidence >= 40:

            self.status_label.config(
                text="SIGNAL: MODERATE"
            )

        elif rpm is not None:

            self.status_label.config(
                text="SIGNAL: LOW CONFIDENCE"
            )

        else:

            self.status_label.config(
                text="LISTENING — NO VALID BPF"
            )

    # =====================================================
    # Plots
    # =====================================================

    def update_plots(
        self,
        result
    ):

        waveform = result.get(
            "waveform"
        )

        frequencies = result.get(
            "frequencies"
        )

        magnitude = result.get(
            "magnitude"
        )

        peaks = result.get(
            "peaks",
            []
        )

        bpf = result.get(
            "bpf"
        )

        # -------------------------------------------------
        # Waveform
        # -------------------------------------------------

        self.ax_waveform.clear()

        if (
            waveform is not None
            and len(waveform) > 0
        ):

            time = (
                np.arange(
                    len(waveform)
                )
                /
                self.samplerate
            )

            # Display only recent audio
            # to keep the plot readable.

            max_samples = min(
                len(waveform),
                self.samplerate
            )

            self.ax_waveform.plot(
                time[:max_samples],
                waveform[:max_samples]
            )

        self.ax_waveform.set_title(
            "Time-Domain Waveform"
        )

        self.ax_waveform.set_xlabel(
            "Time (seconds)"
        )

        self.ax_waveform.set_ylabel(
            "Amplitude"
        )

        self.ax_waveform.grid(
            True,
            alpha=0.25
        )

        # -------------------------------------------------
        # Spectrum
        # -------------------------------------------------

        self.ax_spectrum.clear()

        if (
            frequencies is not None
            and magnitude is not None
            and len(frequencies) > 0
        ):

            self.ax_spectrum.plot(
                frequencies,
                magnitude
            )

        # BPF marker

        if bpf is not None:

            self.ax_spectrum.axvline(
                bpf,
                linestyle="--",
                linewidth=2
            )

            self.ax_spectrum.text(
                bpf,
                self.ax_spectrum.get_ylim()[1]
                * 0.85,
                f"BPF {bpf:.1f} Hz",
                rotation=90,
                verticalalignment="top"
            )

        # -------------------------------------------------
        # Other detected peaks
        # -------------------------------------------------

        for peak in peaks:

            frequency = peak[
                "frequency"
            ]

            amplitude = peak[
                "magnitude"
            ]

            self.ax_spectrum.plot(
                frequency,
                amplitude,
                marker="o"
            )

        self.ax_spectrum.set_title(
            "Frequency Spectrum"
        )

        self.ax_spectrum.set_xlabel(
            "Frequency (Hz)"
        )

        self.ax_spectrum.set_ylabel(
            "Magnitude"
        )

        self.ax_spectrum.set_xlim(
            20,
            3000
        )

        self.ax_spectrum.grid(
            True,
            alpha=0.25
        )

        # -------------------------------------------------
        # Harmonic plot
        # -------------------------------------------------

        self.ax_harmonic.clear()

        if bpf is not None:

            harmonic_numbers = np.arange(
                1,
                7
            )

            harmonic_frequencies = (
                bpf *
                harmonic_numbers
            )

            harmonic_amplitudes = []

            for harmonic_frequency in (
                harmonic_frequencies
            ):

                amplitude = 0.0

                if peaks:

                    nearest = min(
                        peaks,
                        key=lambda peak:
                        abs(
                            peak["frequency"]
                            -
                            harmonic_frequency
                        )
                    )

                    error = abs(
                        nearest["frequency"]
                        -
                        harmonic_frequency
                    )

                    if error <= max(
                        harmonic_frequency * 0.04,
                        8
                    ):

                        amplitude = (
                            nearest["magnitude"]
                        )

                harmonic_amplitudes.append(
                    amplitude
                )

            self.ax_harmonic.bar(
                harmonic_numbers,
                harmonic_amplitudes
            )

            self.ax_harmonic.set_xticks(
                harmonic_numbers
            )

            self.ax_harmonic.set_xticklabels(
                [
                    f"{n}×"
                    for n in harmonic_numbers
                ]
            )

        self.ax_harmonic.set_title(
            "BPF Harmonic Structure"
        )

        self.ax_harmonic.set_xlabel(
            "Harmonic"
        )

        self.ax_harmonic.set_ylabel(
            "Magnitude"
        )

        self.ax_harmonic.grid(
            True,
            axis="y",
            alpha=0.25
        )

        self.canvas.draw_idle()

    # =====================================================
    # Close
    # =====================================================

    def close(self):

        self.running = False

        try:
            self.microphone.stop()
        except Exception:
            pass

        self.root.destroy()


def run_dashboard():

    root = tk.Tk()

    app = DroneRPMDashboard(
        root,
        samplerate=44100,
        device=1,
        blade_count=2
    )

    root.mainloop()