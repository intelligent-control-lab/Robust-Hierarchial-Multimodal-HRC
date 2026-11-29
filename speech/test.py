import pyaudio, wave, time
pa = pyaudio.PyAudio()
idx = 18  # try 19, 20, 14, 15, 16...
rate = 44100
frames_per_buffer = 1024
stream = pa.open(format=pyaudio.paInt16, channels=1, rate=rate,
                 input=True, input_device_index=idx,
                 frames_per_buffer=frames_per_buffer)
buf = []
t0 = time.time()
while time.time() - t0 < 5:
    buf.append(stream.read(frames_per_buffer, exception_on_overflow=False))
stream.stop_stream(); stream.close(); pa.terminate()
wf = wave.open("./test.wav","wb"); wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate)
wf.writeframes(b"".join(buf)); wf.close()
print("Saved test.wav")
