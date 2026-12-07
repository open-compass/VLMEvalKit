"""Pull the sampled frames out of the videos with ffmpeg (frame-exact `select` on the decoded frame index n).
ffmpeg is an external tool, not a Python dependency. Data stays outside the repo (under --data-root)."""
from __future__ import annotations
import shutil
import subprocess
import tempfile
from pathlib import Path


def ffmpeg_command(video, frames: list[int], out_pattern: str) -> list[str]:
    sel = "+".join(rf"eq(n\,{n})" for n in frames)
    return ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video), "-vf", f"select='{sel}'",
            "-vsync", "0", "-q:v", "2", str(out_pattern)]


def _run(cmd):
    if shutil.which(cmd[0]) is None:
        raise RuntimeError("ffmpeg not found on PATH; install it to extract frames")
    subprocess.run(cmd, check=True)


def _find_video(videos_dir: Path, name: str, clip: str) -> Path:
    exact = list(videos_dir.rglob(name))
    if len(exact) == 1:
        return exact[0]
    loose = [p for p in videos_dir.rglob(clip + "*") if p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov")]
    if len(loose) == 1:
        return loose[0]
    if not exact and not loose:
        raise FileNotFoundError(f"no video for clip {clip} (expected {name}) under {videos_dir}")
    raise FileNotFoundError(f"several videos match clip {clip}: {[str(p) for p in exact or loose]}")


def extract_doc(doc: dict, *, videos_dir, data_root, runner=_run, overwrite: bool = False) -> int:
    """Writes every frame's image to data_root/image_path. Returns the number of images written."""
    videos_dir, data_root = Path(videos_dir), Path(data_root)
    by_clip: dict[str, list[dict]] = {}
    for f in doc["frames"]:
        by_clip.setdefault(f["clip"], []).append(f)
    written = 0
    for clip, frames in sorted(by_clip.items()):
        todo = sorted((f for f in frames if overwrite or not (data_root / f["image_path"]).exists()), key=lambda f: f["frame"])
        if not todo:
            continue
        video = _find_video(videos_dir, frames[0]["video"], clip)
        ext = Path(todo[0]["image_path"]).suffix
        with tempfile.TemporaryDirectory() as tmp:
            runner(ffmpeg_command(video, [f["frame"] for f in todo], str(Path(tmp) / f"%06d{ext}")))
            outs = sorted(Path(tmp).glob(f"*{ext}"))
            if len(outs) != len(todo):
                raise RuntimeError(f"{clip}: ffmpeg wrote {len(outs)} frames, expected {len(todo)} "
                                   "(video shorter than annotations, or a variable frame rate?)")
            for f, src in zip(todo, outs):
                dst = data_root / f["image_path"]; dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), dst); written += 1
    return written
