import numpy as np 
import sounddevice as sd 
import soundfile as sf 
import matplotlib.pyplot as plt 
import librosa 
import scipy.signal as sig 
import librosa.display
print("tous les bio")


#parametres du signal
sr = 16000 #تاخد 16000 عينة في الثانية 
duration = 3.0# مدة التسجيل بالثواني 
filename = "record_voix.wav"#  اسم الملف الناتج

print("Enregistrement ... parle maintenant")
#  تسجيل الصوت 
audio = sd.rec(# يبدا التسجيل من الميكروفون 
    int(duration * sr),# يحدد عدد العينات 
    samplerate=sr,#  يحدد تردد اخد العينات 
    channels= 1,# تسجيل احادي القناة Mono 
    dtype="float32"# يخزن العينات مؤقتا كاعداد عشرية 
)

sd.wait()# ينتظر انتهاء التسجيل قبل متابعة التنفيد

#  حفظ الملف 
audio = audio.flatten()
sf.write(filename, audio, sr, subtype="PCM_16") # نحول البيانات الئ مصفوفة احادية البعد ثم نحفطها في ملف wav بترميز pcm 16 bits 
print("Enregistrement sauvergardee :",filename)

# chargement du fichier audio 

y, sr = librosa.load(filename,
        sr = None)

#Axe du temps 
t=np.arange(len(y)) / sr

#transformee du fourier 
Y= np.fft.fft(y)
freqs = np.fft.fftfreq(len(y), 1/
                           sr)

#Spectrogramme
S= np.abs(
    librosa.stft(y, n_fft=1024,
hop_length=256)
)
S_db = librosa.amplitude_to_db(S,ref = np.max)

#Affichage
plt.figure(figsize=(12, 10))

#1. Signal temporel 

plt.subplot(3, 1, 1)
plt.plot(t, y)
plt.title("Onde temporelle")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude")
plt.grid(True)


#2. Spectre frequentiel 
plt.subplot(3, 1, 2)
plt.plot(freqs[:len(freqs)//2],
np.abs(Y[:len(Y)//2]))
plt.title("Spectre (FFT)")
plt.xlabel("Frequence (Hz)")
plt.ylabel("Amplitude")
plt.grid(True)

# 3.Spectrogramme
plt.subplot(3 , 1, 3)
librosa.display.specshow(S_db, sr=sr, x_axis="time",y_axis="hz")
   
plt.title("Spectrogramme (dB)")
plt.colorbar(format ="%+2.0f dB")

plt.tight_layout()
plt.show()

#noveau taux d'echantillonnage 
sr2 = 8000

#reechantillonnage avec filtre anti-aliasing 
y_resampled = librosa.resample(
    y,
    orig_sr=sr,
    target_sr=sr2
)
#sauvegarde du nouveau fichier 
sf.write(
    "record_voix_8khz.wav",
    y_resampled,
    sr2,
    subtype="PCM_16"
)

print("Fichier sauvgarde : record_voix_8khz.wav")

def quantize_uniform(signal,bits):
    max_int = 2 ** (bits - 1) -1 

    ints = np.round(signal * max_int)
    ints = np.clip(ints, -max_int - 1, max_int)
    signal_q = ints / max_int 
    return signal_q

bits_list =[8,4]
for bits in bits_list:
    yq = quantize_uniform(y, bits)

    outname = f"record_voix_pcm_{bits}bits.wav" 
    sf.write(
        outname,
        yq,
        sr,
        subtype="PCM_16"
    )

    print(f"Quantifie({bits}bits):{outname}")

def mesure_snr(orig, recon):
    n=min(len(orig), len(recon))
    orig=orig[:n]
    recon=recon[:n]

    noise = orig - recon

    power_signal = np.mean(orig **2)
    power_noise = np.mean(noise **2)

    snr_db = 10 * np.log10( power_signal / (power_noise + 1e-12))
    return snr_db
for bits in [8,4]:
    yq = quantize_uniform(y, yq)
    snr = mesure_snr(y, yq)


    print(f"Bits={bits} -> SNR = {snr:.2f} dB")

bits = 4 
yq = quantize_uniform(y, bits)

t=np.arrange(len(y))/sr

plt.figure(figsize=(10,6))

plt.subplot(2, 1 ,1)
plt.plot(t, y , label="Original")
plt.plot(t, yq, alpha=0.7,label="Quantifie(4 bits)")
plt.legend()
plt.title("Comparaison onde quantifiee")
plt.xlabel("Temps (s)")

plt.subplot(2, 1, 2)
plt.plot(t, y -yq)
plt.title("Erreur de quantification")
plt.xlabel("Temps (s)")

plt.tight_layout()
plt.show()

# PCM 8 bits unsigned
y8 = quantize_uniform(y, 8)
y8_unsigned = np.clip(
    np.round((y8 + 1) * 127.5),
    0,
    255
).astype(np.uint8)

sf.write(
    "record_voix_pcm_8bits.wav",
    y8_unsigned,
    sr,
    subtype="PCM_U8"
)

# PCM 16 bits
y16 = quantize_uniform(y, 16)

sf.write(
    "record_voix_pcm_16bits.wav",
    y16,
    sr,
    subtype="PCM_16"
)



def simple_adpcm_encode(signal, bits):
    max_int = 2 ** (bits - 1) - 1

    pred = 0.0
    encoded = []
    recon = np.zeros_like(signal)

    for i, x in enumerate(signal):
        e = x - pred

        q = np.round(e * max_int) / max_int
        encoded.append(q)

        rec = pred + q
        recon[i] = rec

        pred = rec

    return np.array(encoded), recon


enc, recon = simple_adpcm_encode(y, bits=4)

print("SNR ADPCM simple:", mesure_snr(y, recon))