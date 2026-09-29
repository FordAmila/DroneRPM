#waveform.py
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class WaveformPlot:
    """
    Advanced Oscilloscope Waveform Display.
    Featuring:
    - High-contrast tactical dark theme.
    - Cleaned vs Raw dual trace display.
    - RMS & Peak level readouts.
    - Non-clearing fast line updates for smooth frame rates.
    """

    def __init__(self, parent):
        self.figure = Figure(
            figsize=(7, 2.2),
            dpi=95,
            facecolor="#0B0F19"
        )
        self.figure.subplots_adjust(
            left=0.08, right=0.96, top=0.85, bottom=0.22
        )

        self.axis = self.figure.add_subplot(111, facecolor="#0F172A")

        # Styling
        self.axis.tick_params(colors="#94A3B8", labelsize=8)
        for spine in self.axis.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(1.0)

        self.axis.set_title(
            "TIME DOMAIN WAVEFORM",
            color="#38BDF8",
            fontsize=10,
            fontweight="bold",
            pad=6
        )
        self.axis.set_xlabel("Time (ms)", color="#94A3B8", fontsize=8)
        self.axis.set_ylabel("Amplitude", color="#94A3B8", fontsize=8)
        self.axis.grid(True, color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.8)

        # Plot artists
        self.raw_line, = self.axis.plot(
            [], [],
            color="#475569",
            linewidth=0.8,
            alpha=0.6,
            label="Raw Signal",
            zorder=2
        )

        self.clean_line, = self.axis.plot(
            [], [],
            color="#38BDF8",
            linewidth=1.2,
            label="Filtered Signal",
            zorder=3
        )

        self.rms_text = self.axis.text(
            0.98, 0.90,
            "RMS: 0.00 | Peak: 0.00",
            transform=self.axis.transAxes,
            color="#94A3B8",
            fontsize=7.5,
            ha="right",
            va="top",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#1E293B", edgecolor="#334155", alpha=0.8)
        )

        self.show_raw = True

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=parent
        )
        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

    def set_show_raw(self, show):
        self.show_raw = bool(show)
        if not self.show_raw:
            self.raw_line.set_data([], [])
        self.canvas.draw_idle()

    def update(self, signal, sample_rate, raw_signal=None):
        if signal is None or len(signal) == 0:
            return

        n_samples = len(signal)
        # Convert time to milliseconds
        time_ms = (np.arange(n_samples) / float(sample_rate)) * 1000.0

        # Update clean signal
        self.clean_line.set_data(time_ms, signal)

        # Update raw signal
        if self.show_raw and raw_signal is not None and len(raw_signal) == n_samples:
            self.raw_line.set_data(time_ms, raw_signal)
        else:
            self.raw_line.set_data([], [])

        # Calculate metrics
        rms = float(np.sqrt(np.mean(signal ** 2)))
        peak = float(np.max(np.abs(signal)))
        self.rms_text.set_text(f"RMS: {rms:.3f} | Peak: {peak:.3f}")

        # Update limits
        self.axis.set_xlim(time_ms[0], time_ms[-1])
        y_max = max(0.1, peak * 1.25)
        self.axis.set_ylim(-y_max, y_max)

        self.canvas.draw_idle()