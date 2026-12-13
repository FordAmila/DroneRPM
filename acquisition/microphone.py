#microphone.py
import queue
import numpy as np
import sounddevice as sd


class Microphone:
    def __init__(
        self,
        samplerate=44100,
        blocksize=4096,
        channels=1,
        device=None
    ):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.channels = channels
        self.device = device

        self.audio_queue = queue.Queue(maxsize=100)
        self.stream = None
        self.last_status = None
        self.overflow_count = 0
        self.underflow_count = 0
        self.last_rms = 0.0
        self.last_peak = 0.0

    # ---------------------------------------------------------
    # DEVICE FUNCTIONS
    # ---------------------------------------------------------

    @staticmethod
    def list_input_devices():
        """Return all available audio input devices."""
        devices = sd.query_devices()

        input_devices = []

        for index, device in enumerate(devices):
            if device["max_input_channels"] > 0:
                input_devices.append({
                    "index": index,
                    "name": device["name"],
                    "channels": device["max_input_channels"],
                    "samplerate": device["default_samplerate"]
                })

        return input_devices

    @staticmethod
    def print_input_devices():
        """Print available microphones to the terminal."""
        print("\nAvailable input devices:")
        print("-" * 70)

    @staticmethod
    def normalize_device_index(device):
        """Normalize SoundDevice device values to an integer input index."""
        if device is None:
            return None

        if isinstance(device, (int, np.integer)):
            return int(device)

        if hasattr(device, "__getitem__"):
            try:
                return Microphone.normalize_device_index(device[0])
            except (IndexError, KeyError, TypeError):
                return None

        try:
            return int(device)
        except (TypeError, ValueError):
            return None

        devices = Microphone.list_input_devices()

        if not devices:
            print("NO INPUT DEVICES FOUND.")
            return

        for device in devices:
            print(
                f"[{device['index']}] "
                f"{device['name']} | "
                f"Channels: {device['channels']} | "
                f"Default SR: {device['samplerate']:.0f} Hz"
            )

        print("-" * 70)

    # ---------------------------------------------------------
    # CALLBACK
    # ---------------------------------------------------------

    def _callback(self, indata, frames, time, status):
        if status:
            self.last_status = str(status)
            status_text = str(status).lower()
            if "overflow" in status_text:
                self.overflow_count += 1
            elif "underflow" in status_text:
                self.underflow_count += 1

        if indata is not None:
            if indata.ndim > 1:
                if self.channels == 1:
                    audio = indata[:, 0].copy()
                else:
                    audio = np.mean(indata, axis=1, dtype=np.float32)
            else:
                audio = np.asarray(indata, dtype=np.float32).copy()

            self.last_rms = float(np.sqrt(np.mean(audio ** 2)))
            self.last_peak = float(np.max(np.abs(audio)))

            try:
                self.audio_queue.put_nowait(audio)
            except queue.Full:
                self.overflow_count += 1
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.audio_queue.put_nowait(audio)
                except queue.Full:
                    pass

    # ---------------------------------------------------------
    # START
    # ---------------------------------------------------------

    def start(self):
        if self.stream is not None:
            return

        try:
            self.device = self.normalize_device_index(self.device)

            # -------------------------------------------------
            # Automatically select an input device if none
            # was specified.
            # -------------------------------------------------
            if self.device is None:
                default_device = sd.default.device
                input_device = self.normalize_device_index(default_device)

                # If Windows has no valid default input device,
                # find the first available microphone.
                if input_device is None or input_device < 0:
                    devices = self.list_input_devices()

                    if not devices:
                        raise RuntimeError(
                            "No microphone/input device was found."
                        )

                    input_device = devices[0]["index"]

                self.device = input_device

            # -------------------------------------------------
            # Verify the selected device.
            # -------------------------------------------------
            device_info = sd.query_devices(self.device)

            if device_info["max_input_channels"] <= 0:
                raise RuntimeError(
                    f"Device [{self.device}] is not an input device."
                )

            print(
                f"\nUsing microphone: "
                f"[{self.device}] {device_info['name']}"
            )

            # -------------------------------------------------
            # Check requested audio settings.
            # -------------------------------------------------
            try:
                sd.check_input_settings(
                    device=self.device,
                    samplerate=self.samplerate,
                    channels=self.channels
                )

            except sd.PortAudioError:
                print(
                    f"44100 Hz is not supported by "
                    f"device [{self.device}]."
                )

                # Use the device's native/default rate.
                self.samplerate = int(
                    device_info["default_samplerate"]
                )

                print(
                    f"Using device default sample rate: "
                    f"{self.samplerate} Hz"
                )

                sd.check_input_settings(
                    device=self.device,
                    samplerate=self.samplerate,
                    channels=self.channels
                )

            # -------------------------------------------------
            # Create audio stream.
            # -------------------------------------------------
            self.stream = sd.InputStream(
                device=self.device,
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                channels=self.channels,
                dtype="float32",
                callback=self._callback
            )

            self.stream.start()

            print("Microphone started successfully.")

        except Exception as e:
            self.stream = None

            print("\nMICROPHONE ERROR")
            print("-" * 50)
            print(str(e))
            print("-" * 50)

            raise

    # ---------------------------------------------------------
    # STOP
    # ---------------------------------------------------------

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        print("Microphone stopped.")

    # ---------------------------------------------------------
    # CLEAR BUFFER
    # ---------------------------------------------------------

    def clear_queue(self):
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    # ---------------------------------------------------------
    # GET AUDIO
    # ---------------------------------------------------------

    def get_audio(self):
        """Return all currently available audio samples."""

        chunks = []

        while not self.audio_queue.empty():
            try:
                chunks.append(
                    self.audio_queue.get_nowait()
                )
            except queue.Empty:
                break

        if not chunks:
            return np.array([], dtype=np.float32)

        return np.concatenate(chunks)

    # ---------------------------------------------------------
    # STATUS
    # ---------------------------------------------------------

    def is_running(self):
        return self.stream is not None and self.stream.active

    def get_diagnostics(self):
        device_name = None
        if self.device is not None:
            try:
                device_name = sd.query_devices(self.device)["name"]
            except Exception:
                device_name = str(self.device)

        return {
            "device": device_name,
            "device_index": self.device,
            "samplerate": self.samplerate,
            "channels": self.channels,
            "rms": self.last_rms,
            "peak": self.last_peak,
            "running": self.is_running(),
            "overflow_count": self.overflow_count,
            "underflow_count": self.underflow_count,
            "buffer_size": self.audio_queue.qsize(),
            "last_status": self.last_status,
        }