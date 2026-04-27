import ffmpeg
import librosa
import numpy as np

INPUT = "test.mp4"
OUTPUT = "result_no_silence.mp4"

print("🤖 AI 正在分析静音...")
y, sr = librosa.load(INPUT, sr=None)
duration = librosa.get_duration(y=y, sr=sr)

SILENCE_THRESHOLD = 0.006
STEP = 0.5
valid = []
current = None

for t in np.arange(0, duration, STEP):
    chunk = y[int(t*sr) : int((t+STEP)*sr)]
    rms = np.sqrt(np.mean(chunk ** 2))
    if rms > SILENCE_THRESHOLD:
        if current is None:
            current = t
    else:
        if current is not None:
            valid.append((round(current,1), round(t,1)))
            current = None
if current:
    valid.append((round(current,1), round(duration,1)))

print("✅ 保留片段：", valid)

vs = []
as_ = []
for s, e in valid:
    vs.append(ffmpeg.input(INPUT, ss=s, to=e).filter("scale", -2, 720))
    as_.append(ffmpeg.input(INPUT, ss=s, to=e).audio)

v = ffmpeg.concat(*vs, v=1, a=0)
a = ffmpeg.concat(*as_, v=0, a=1)

ffmpeg.output(v, a, OUTPUT, crf=26, acodec="aac").overwrite_output().run(quiet=True)
print("🎉 完成！已删除静音")