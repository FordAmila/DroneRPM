import sounddevice as sd
import numpy as np
import queue


class Microphone:
    def __init__(self, sample_rate=44100, block_size=4096, channels=1):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.channels = channels

        self.audio_queue = queue.Queue()
        self.stream = None

    def _callback(self, indata, frames, time, status):
        if status:
            print("Audio status:", status)

        audio = indata[:, 0].copy()
        self.audio_queue.put(audio)

    def start(self):
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=self.channels,
            dtype="float32",
            callback=self._callback
        )

        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def get_audio(self):
        try:
            audio = self.audio_queue.get_nowait()
            return audio
        except queue.Empty:
            return None

    def clear_queue(self):
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break