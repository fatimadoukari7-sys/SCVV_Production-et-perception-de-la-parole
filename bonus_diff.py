import numpy as np
import librosa
import soundfile as sf


def measure_snr(orig, recon):
    n = min(len(orig), len(recon))
    x = np.asarray(orig[:n], dtype=float)
    xr = np.asarray(recon[:n], dtype=float)
    ps = np.mean(x ** 2)
    pn = np.mean((x - xr) ** 2)
    if ps == 0:
        return float("-inf")
    if pn == 0:
        return float("inf")
    return 10 * np.log10(ps / pn)


def simple_differential_demo(signal, bits=4):
    if not 2 <= bits <= 16:
        raise ValueError("bits doit être compris entre 2 et 16")
    x = np.clip(np.asarray(signal, dtype=float), -1.0, 1.0)
    step = 1.0 / (2 ** (bits - 1))
    pred = 0.0
    recon = np.zeros_like(x)
    for i, sample in enumerate(x):
        err = sample - pred
        qerr = np.clip(np.round(err / step) * step, -1.0, 1.0)
        rec = np.clip(pred + qerr, -1.0, 1.0)
        recon[i] = rec
        pred = rec
    return recon


y_tel, sr_tel = librosa.load("record_tel.wav", sr=None, mono=True)
y_pc, sr_pc_file = librosa.load("record_pc.wav", sr=None, mono=True)

recon_tel = simple_differential_demo(y_tel, bits=4)
print("SNR différentiel (téléphone, 4 bits) :",
      f"{measure_snr(y_tel, recon_tel):.2f} dB")

recon_pc = simple_differential_demo(y_pc, bits=4)
print("SNR différentiel (PC, 4 bits) :",
      f"{measure_snr(y_pc, recon_pc):.2f} dB")

# اختياري: حفظ الملفات للاستماع
sf.write("tel_diff_4bits.wav", recon_tel, sr_tel, subtype="PCM_16")
sf.write("pc_diff_4bits.wav", recon_pc, sr_pc_file, subtype="PCM_16")