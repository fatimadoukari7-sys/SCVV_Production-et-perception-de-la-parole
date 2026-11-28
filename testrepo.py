import soundfile as sf, numpy as np
for f in ["record_tel.wav", "record_pc.wav",
          "record_tel_8kHz.wav", "record_pc_8kHz.wav"]:
    info = sf.info(f)
    y, sr = sf.read(f)
    if y.ndim == 2: y = y.mean(axis=1)
    rms = np.sqrt(np.mean(y**2))
    print(f, "|", info.format, info.subtype, "|", info.samplerate, "Hz |",
          info.channels, "ch |", f"{info.duration:.2f} s |",
          f"max={np.max(np.abs(y)):.4f} | RMS={rms:.4f}")