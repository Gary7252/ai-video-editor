import ffmpeg
import whisper

INPUT = "test.mp4"
OUTPUT = "result_subtitle.mp4"
OFFSET = 14
END = 60

model = whisper.load_model("small")
res = model.transcribe(INPUT, language="en", task="transcribe", verbose=False)

subs = []
for s in res["segments"]:
    st = s["start"]
    ed = s["end"]
    txt = s["text"].strip()
    if st < END and ed > OFFSET:
        subs.append((st - OFFSET, ed - OFFSET, txt))

v = ffmpeg.input(INPUT, ss=OFFSET, to=END).filter("scale", -2, 720)
for s, e, t in subs:
    v = v.filter("drawtext", text=t, fontcolor="white", fontsize=36,
                 x="(w-text_w)/2", y="h-60", fontfile="arial",
                 enable=f"between(t,{s},{e})")

a = ffmpeg.input(INPUT, ss=OFFSET, to=END).audio
ffmpeg.output(v, a, OUTPUT, crf=26, acodec="aac").overwrite_output().run(quiet=True)
print("✅ 字幕同步完成")