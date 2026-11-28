import sounddevice as sd
import soundfile as sf
import numpy as np
sr_pc = 16000
# fréquence demandée en Hz
duration = 5.0
# durée en secondes
filename_pc = "record_pc.wav"
print("Périphériques audio disponibles :")
print(sd.query_devices())
print(sd.default.device)
print("Enregistrement : parlez maintenant.")

audio_pc = sd.rec(
int(duration * sr_pc),
samplerate=sr_pc,
channels=1,
dtype="float32"
)
sd.wait()
audio_pc = audio_pc.flatten()
sf.write(filename_pc, audio_pc, sr_pc, subtype="PCM_16")
print("Fichier sauvegardé :", filename_pc)