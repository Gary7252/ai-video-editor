import ffmpeg
import librosa
import numpy as np
import whisper

INPUT = "test.mp4"
OUTPUT = "result_beat.mp4"

print("🤖 分析人声...")
y, sr = librosa.load(INPUT, sr=None)
dur = librosa.get_duration(y=y, sr=sr)

valid = []
current = None
for t in np.arange(0, dur, 0.5):
    c = y[int(t*sr):int((t+0.5)*sr)]
    rms = np.sqrt(np.mean(c**2))
    if rms > 0.006:
        if current is None:
            current = t
    else:
        if current:
            valid.append((current, t))
            current = None
if current:
    valid.append((current, dur))

print("🎵 检测节拍...")
tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
btimes = list(librosa.frames_to_time(beats, sr=sr))

print("📝 识别字幕...")
model = whisper.load_model("small")
res = model.transcribe(INPUT, language="en", verbose=False)
subs = [(s["start"], s["end"], s["text"].strip()) for s in res["segments"]]

vs, aus = [], []
for seg_s, seg_e in valid:
    seg_dur = seg_e - seg_s
    cuts = [seg_s] + [b for b in btimes if seg_s < b < seg_e] + [seg_e]
    for i in range(len(cuts)-1):
        s, e = cuts[i], cuts[i+1]
        vc = ffmpeg.input(INPUT, ss=s, to=e).filter("scale", -2, 720)
        for st, ed, tx in subs:
            if st < e and ed > s:
                vc = vc.filter("drawtext", text=tx, fontcolor="white", fontsize=36,
                               x="(w-text_w)/2", y="h-60", fontfile="arial",
                               enable=f"between(t,{st-s},{ed-s})")
        vs.append(vc)
        aus.append(ffmpeg.input(INPUT, ss=s, to=e).audio)

v = ffmpeg.concat(*vs, v=1, a=0)
a = ffmpeg.concat(*aus, v=0, a=1)
ffmpeg.output(v, a, OUTPUT, crf=26, acodec="aac").overwrite_output().run(quiet=True)

print("🎉 AI 自动卡点剪辑完成！")