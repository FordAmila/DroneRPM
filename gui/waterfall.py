#waterfall.py
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from processing.fft_analysis import compute_spectrum_db


class WaterfallPlot:
    """
    Real-Time Spectrogram Waterfall Display.
    Renders rolling frequency vs time acoustic intensity.
    Ideal for tracking propeller spool-up, pitch drift, and harmonics over time.
    """

    def __init__(self, parent, history_length=80, max_freq=3000.0):
        self.history_length = history_length
        self.max_freq = max_freq
        self.num_bins = 250

        # Buffer: rows = time, cols = frequency bins
        self.buffer = np.full(
            (self.history_length, self.num_bins),
            -90.0,
            dtype=np.float32
        )

        self.figure = Figure(
            figsize=(7, 3.2),
            dpi=95,
            facecolor="#0B0F19"
        )
        self.figure.subplots_adjust(
            left=0.08, right=0.92, top=0.88, bottom=0.18
        )

        self.axis = self.figure.add_subplot(111, facecolor="#0F172A")
        self.axis.tick_params(colors="#94A3B8", labelsize=8)
        for spine in self.axis.spines.values():
            spine.set_color("#334155")

        self.axis.set_title(
            "REAL-TIME SPECTROGRAM WATERFALL",
            color="#38BDF8",
            fontsize=10,
            fontweight="bold",
            pad=8
        )
        self.axis.set_xlabel("Frequency (Hz)", color="#94A3B8", fontsize=8)
        self.axis.set_ylabel("History (Frames)", color="#94A3B8", fontsize=8)

        # Image display
        self.im = self.axis.imshow(
            self.buffer,
            aspect="auto",
            origin="lower",
            cmap="inferno",
            extent=[0, self.max_freq, 0, self.history_length],
            vmin=-80.0,
            vmax=0.0,
            interpolation="bilinear"
        )

        # Colorbar
        cbar_ax = self.figure.add_axes([0.93, 0.18, 0.02, 0.70])
        cbar = self.figure.colorbar(self.im, cax=cbar_ax)
        cbar.ax.tick_params(colors="#94A3B8", labelsize=7)
        cbar.set_label("dBFS", color="#94A3B8", fontsize=8)
        cbar.outline.set_edgecolor("#334155")

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=parent
        )
        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

    def set_colormap(self, cmap_name):
        self.im.set_cmap(cmap_name)
        self.canvas.draw_idle()

    def reset(self):
        self.buffer.fill(-90.0)
        self.im.set_data(self.buffer)
        self.canvas.draw_idle()

    def update(self, frequencies, magnitude):
        if frequencies is None or len(frequencies) == 0:
            return

        mask = frequencies <= self.max_freq
        f_sub = frequencies[mask]
        m_sub = magnitude[mask]

        if len(f_sub) < 2:
            return

        db_vals = compute_spectrum_db(m_sub, ref_val=1.0, min_db=-90.0)

        # Resample to fixed num_bins for consistent image resolution
        target_f = np.linspace(0, self.max_freq, self.num_bins)
        resampled_db = np.interp(target_f, f_sub, db_vals)

        # Roll buffer down and insert new row at top
        self.buffer = np.roll(self.buffer, shift=-1, axis=0)
        self.buffer[-1, :] = resampled_db

        self.im.set_data(self.buffer)
        self.canvas.draw_idle()
