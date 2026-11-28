import numpy as np
import soundfile as sf
import librosa


def quantize_uniform(signal, bits):
    if not 2 <= bits <= 32:
        raise ValueError("bits doit être compris entre 2 et 32")
    x = np.clip(np.asarray(signal, dtype=float), -1.0, 1.0)
    scale = 2 ** (bits - 1)
    q = np.round(x * scale)
    q = np.clip(q, -scale, scale - 1)
    return q / scale


def measure_snr(orig, recon):
    n = min(len(orig), len(recon))
    x = np.asarray(orig[:n], dtype=float)
    xr = np.asarray(recon[:n], dtype=float)
    noise = x - xr
    ps = np.mean(x ** 2)
    pn = np.mean(noise ** 2)
    if ps == 0:
        return float("-inf")
    if pn == 0:
        return float("inf")
    return 10 * np.log10(ps / pn)


def quantization_experiment(y, sr, prefix):
    for bits in [8, 4, 2]:
        yq = quantize_uniform(y, bits)
        name = f"{prefix}_quant_{bits}bits.wav"
        # WAV stocké en PCM 16 bits ; la quantification est simulée.
        sf.write(name, yq, sr, subtype="PCM_16")
        print(f"{prefix} | {bits} bits | SNR = {measure_snr(y, yq):.2f} dB | {name}")


# --- Chargement des enregistrements ---
y_tel, sr_tel = librosa.load("record_tel.wav", sr=None, mono=True)
y_pc, sr_pc_file = librosa.load("record_pc.wav", sr=None, mono=True)

quantization_experiment(y_tel, sr_tel, "tel")
quantization_experiment(y_pc, sr_pc_file, "pc")