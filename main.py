import tkinter as tk

from acquisition.microphone import Microphone
from gui.dashboard import Dashboard


def main():

    sample_rate = 44100
    block_size = 4096

    microphone = Microphone(
        sample_rate=sample_rate,
        block_size=block_size
    )

    root = tk.Tk()

    app = Dashboard(
        root,
        microphone
    )

    def on_close():

        app.stop()

        root.destroy()

    root.protocol(
        "WM_DELETE_WINDOW",
        on_close
    )

    root.mainloop()


if __name__ == "__main__":
    main()