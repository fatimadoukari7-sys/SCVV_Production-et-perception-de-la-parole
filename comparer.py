import soundfile as sf
for f in ["record_tel.wav", "record_pc.wav"]:
    print(sf.info(f))