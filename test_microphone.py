import time
import numpy as np

from acquisition.microphone import Microphone


mic = Microphone(
    samplerate=44100,
    blocksize=4096,
    channels=1,
    device=None
)

mic.print_input_devices()

print("\nStarting microphone...")
mic.start()

print("Listening for 5 seconds...")
time.sleep(5)

audio = mic.get_audio()

mic.stop()

print("\nRESULT")
print("-" * 40)
print("Samples:", len(audio))

if len(audio) > 0:
    print("Peak:", np.max(np.abs(audio)))
    print("RMS:", np.sqrt(np.mean(audio ** 2)))
    print("Audio detected:", np.max(np.abs(audio)) > 0.001)
else:
    print("NO AUDIO DATA RECEIVED.")