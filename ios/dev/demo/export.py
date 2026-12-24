"""Turns a raw screen recording and its step log into an MP4 and a GIF.

Waiting (model work) is played faster than interaction, and a small label in the corner says how much.
Nothing is cut: every part of the recording is in the result, only played faster.
"""
import json, math, os, subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFont

NICE = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
WAIT_BUDGET = 3.0      # seconds of film a single wait should take at most
MIN_WAIT = 3.0         # a wait shorter than this plays at 1x
GIF_LIMIT = 15 * 1024 * 1024
GIF_WIDTHS = [720, 600]
GIF_FPS = [15, 12, 10, 8, 6]
FONTS = ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Helvetica.ttc"]


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames:format=duration",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    return int(stream["width"]), int(stream["height"]), float(data["format"]["duration"]), int(stream.get("nb_frames") or 0)


def speed_for(kind, seconds):
    if kind == "type":
        return 3 if seconds >= 3 else 1
    if kind != "wait" or seconds < MIN_WAIT:
        return 1
    need = seconds / WAIT_BUDGET
    return next((n for n in NICE if n >= need), NICE[-1])


def segments(steps, total, lag):
    """[(start, end, kind, name, speed)] covering the whole recording. The launch before the first
    step counts as waiting."""
    marks = [(0.0, "act", "start")] + [(max(t - lag, 0.0), kind, name) for t, kind, name in steps]
    out = []
    for i, (start, kind, name) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else total
        if end - start < 0.05:
            continue
        out.append((start, end, kind, name, speed_for(kind, end - start)))
    return out


def label_image(text, width, path):
    height = int(width * 0.055)
    font = None
    for candidate in FONTS:
        try:
            font = ImageFont.truetype(candidate, int(height * 0.62)); break
        except OSError:
            continue
    font = font or ImageFont.load_default()
    box = Image.new("RGBA", (int(height * 2.0), height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(box)
    draw.rounded_rectangle((0, 0, box.width - 1, height - 1), radius=height // 2, fill=(20, 20, 22, 190))
    draw.text((box.width / 2, height / 2), text, font=font, fill=(255, 255, 255, 255), anchor="mm")
    box.save(path)
    return box.size


def export(raw, steps, out_base, lag=0.0):
    """Writes out_base.mp4 and out_base.gif. Returns a dict of what was made."""
    width, height, total, _ = probe(raw)
    segs = segments(steps, total, lag)
    if not segs:
        raise SystemExit("REFUSING: the recording has no usable part")
    tmp = tempfile.mkdtemp(prefix="demo-export-")
    labels = {}
    for speed in sorted({s[4] for s in segs}):
        path = os.path.join(tmp, f"label-{speed}.png")
        label_image(f"{speed}x", width, path)
        labels[speed] = path
    inputs = ["-i", raw]
    for speed, path in labels.items():
        inputs += ["-i", path]
    index = {speed: i + 1 for i, speed in enumerate(labels)}
    margin = int(width * 0.035)
    parts, names = [], []
    for i, (start, end, kind, name, speed) in enumerate(segs):
        parts.append(f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=(PTS-STARTPTS)/{speed},fps=30[s{i}]")
        parts.append(f"[s{i}][{index[speed]}:v]overlay=x=W-w-{margin}:y={int(height * 0.062)}[o{i}]")
        names.append(f"[o{i}]")
    parts.append("".join(names) + f"concat=n={len(segs)}:v=1:a=0,format=yuv420p[out]")
    script = os.path.join(tmp, "filter.txt")
    open(script, "w").write(";\n".join(parts))
    mp4 = out_base + ".mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", *inputs, "-/filter_complex", script, "-map", "[out]",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-movflags", "+faststart", mp4], check=True)
    seconds = probe(mp4)[2]
    gif, gif_info = make_gif(mp4, out_base + ".gif", tmp)
    return {"mp4": mp4, "gif": gif, "gif_info": gif_info, "seconds": seconds, "segments": segs, "size": (width, height)}


def make_gif(mp4, gif, tmp):
    palette = os.path.join(tmp, "palette.png")
    for width in GIF_WIDTHS:
        for fps in GIF_FPS:
            base = f"fps={fps},scale={width}:-1:flags=lanczos"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vf", f"{base},palettegen=stats_mode=diff", palette], check=True)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-i", palette, "-lavfi",
                            f"{base}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", "-loop", "0", gif], check=True)
            size = os.path.getsize(gif)
            if size <= GIF_LIMIT:
                return gif, f"{width} px wide, {fps} fps, {size / 1048576:.1f} MB"
    os.remove(gif)
    raise SystemExit(f"REFUSING: the GIF is still over 15 MB at {GIF_WIDTHS[-1]} px and {GIF_FPS[-1]} fps; the clip is too long")


if __name__ == "__main__":
    raw, steps_file, base = sys.argv[1:4]
    steps = [tuple(s) for s in json.load(open(steps_file))]
    print(export(raw, steps, base))
