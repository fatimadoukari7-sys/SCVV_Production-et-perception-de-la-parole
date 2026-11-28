import librosa
import soundfile as sf

def resample_to_8k(y, sr, output_name):
    y8 = librosa.resample(y, orig_sr=sr, target_sr=8000)
    sf.write(output_name, y8, 8000, subtype="PCM_16")
    print("Sauvegardé :", output_name)
    return y8

y_tel, sr_tel = librosa.load("record_tel.wav", sr=None, mono=True)
y_pc, sr_pc = librosa.load("record_pc.wav", sr=None, mono=True)

resample_to_8k(y_tel, sr_tel, "record_tel_8kHz.wav")
resample_to_8k(y_pc, sr_pc, "record_pc_8kHz.wav")