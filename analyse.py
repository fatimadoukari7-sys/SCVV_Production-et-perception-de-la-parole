import soundfile as sf
import numpy as np
import librosa  # <--- أضيفي مكتبة librosa هنا

def load_audio_mono(filename):
    audio, sr = sf.read(filename)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) == 0:
        raise ValueError(f"Fichier audio vide : {filename}")
    print(f"Fichier : {filename}")
    print(f"Fréquence : {sr} Hz")
    print(f"Durée : {len(audio)/sr:.2f} s")
    print(f"Amplitude maximale : {np.max(np.abs(audio)):.4f}")
    return audio, sr

y_tel, sr_tel = load_audio_mono("record_tel.wav")
y_pc, sr_pc_file = load_audio_mono("record_pc.wav")

