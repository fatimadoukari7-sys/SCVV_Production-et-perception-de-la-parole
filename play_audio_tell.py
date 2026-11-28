import sounddevice as sd
import soundfile as sf

filename_pc = "record_tel_8kHz.wav"

print(f"Lecture du fichier : {filename_pc}")
# قراءة الملف الصوتي ومعدل العينة الخاص به
audio_data, sr = sf.read(filename_pc)

# تشغيل الصوت عبر السماعات
sd.play(audio_data, sr)
sd.wait()
print("Fin de la lecture.")