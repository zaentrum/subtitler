"""A read that fails halfway: ffmpeg ends with exit code 0 and says so, or says nothing and the
sound is short. ffmpeg and ffprobe here are scripts that do just that."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from subtitler import asr, cli, extract, job, original

SAID = "Error during demuxing: Input/output error"
INFO = {"streams": [{"index": 0, "codec_type": "audio", "codec_name": "aac", "channels": 2,
                     "tags": {"language": "eng", "DURATION": "00:01:00.000000000"}},
                    {"index": 1, "codec_type": "subtitle", "codec_name": "subrip", "tags": {"language": "eng"}},
                    {"index": 2, "codec_type": "subtitle", "codec_name": "hdmv_pgs_subtitle",
                     "tags": {"language": "ger"}}],
        "format": {"duration": "60.0"}}


def script(path: Path, body: str) -> None:
    path.write_text(f"#!{sys.executable}\nimport json, os, sys\n{body}\n")
    path.chmod(0o755)


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """Sets up ffprobe and ffmpeg on the PATH: ffmpeg writes `seconds` of sound, or a cue, to each
    output, says `said` in a run whose arguments hold `on`, and exits 0."""
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")

    def make(said: str = "", seconds: float = 60.0, on: str = "-i", probe_said: str = "") -> None:
        script(folder / "ffprobe", f"sys.stderr.write({probe_said!r}); print({json.dumps(INFO)!r})")
        script(folder / "ffmpeg", f"""
for i, a in enumerate(sys.argv):
    if a.endswith((".wav", ".part", ".sup")):
        data = (b"x" * (44 + int({seconds} * 32000)) if a.endswith(".wav")
                else b"WEBVTT\\n\\n00:01.000 --> 00:02.000\\nHello.\\n")
        open(a, "wb").write(data)
if {on!r} in sys.argv:
    print({said!r}, file=sys.stderr)""")

    return make


def read_title(tmp_path: Path) -> job.Title:
    t = job.Title(id="t", name="T", original=tmp_path / "original.mkv")
    ready = {"t": threading.Event()}
    job.read_ahead([t], tmp_path, None, ready)
    return t


@pytest.mark.parametrize("fault, why", [
    ({"said": SAID}, "Input/output error"),
    ({"said": "[matroska,webm @ 0x1] Read error"}, "Read error"),
    ({"probe_said": "original.mkv: Stale file handle\n"}, "Stale file handle"),
    ({"seconds": 30.0}, "only 30.0 s of 60.0 s"),
])
def test_sound_read_in_part_is_not_transcribed(tmp_path, tools, fault, why):
    tools(**fault)
    t = read_title(tmp_path)
    assert t.error and why in t.error
    assert not (tmp_path / "t.wav").exists()


@pytest.mark.parametrize("said", ["", "[aac @ 0x1] decode_band_types: Invalid data", "  title : Read error"])
def test_whole_sound_is_read_whatever_else_ffmpeg_says(tmp_path, tools, said):
    tools(said=said, seconds=59.5)
    assert read_title(tmp_path).error is None
    assert (tmp_path / "t.wav").exists()


@pytest.mark.parametrize("on", ["webvtt", "sup"])  # the text tracks' read, the image tracks'
def test_a_title_whose_tracks_were_read_in_part_fails_and_keeps_nothing(tmp_path, tools, on):
    tools(said=SAID, on=on)
    titles = tmp_path / "titles.json"
    titles.write_text(json.dumps([{"id": "t", "original": "original.mkv"}]))
    out = tmp_path / "out"
    assert extract.main(["--titles", str(titles), "--out", str(out), "--languages", "en,de"]) == 1
    assert "Input/output error" in json.loads((out / "t" / "extracted.json").read_text())["error"]
    assert [p.name for p in (out / "t").iterdir()] == ["extracted.json"]


def rendition(folder: Path, present: list[int]) -> Path:
    """Four segments of 10 s, of which `present` are there."""
    folder.mkdir(parents=True)
    lines = ['#EXT-X-MAP:URI="init.mp4"'] + [x for k in range(4) for x in ("#EXTINF:10.0,", f"{k}.m4s")]
    (folder / "playlist.m3u8").write_text("\n".join(lines))
    for name in ["init.mp4"] + [f"{k}.m4s" for k in present]:
        (folder / name).write_bytes(b"x")
    return folder


def decoder(tmp_path: Path, seconds: float) -> None:
    script(tmp_path / "bin" / "ffprobe", "print('0.0')")
    script(tmp_path / "bin" / "ffmpeg",
           f"sys.stdin.buffer.read(); open(sys.argv[-1], 'wb').write(b'x' * (44 + int({seconds} * 32000)))")


def test_a_short_decode_of_a_rendition_is_an_error(tmp_path, tools):
    tools()
    decoder(tmp_path, 25.0)
    with pytest.raises(RuntimeError, match="only 25.0 s of 40.0 s"):
        asr.extract(rendition(tmp_path / "a0", [0, 1, 2, 3]), tmp_path / "a.wav")


@pytest.mark.parametrize("present, left", [([0, 1, 2, 3], None), ([1, 2], [[0.0, 10.0], [30.0, 40.0]]),
                                           ([0, 2, 3], [[0.0, 20.0]])])
def test_sound_outside_the_segments_decoded_is_named(tmp_path, tools, monkeypatch, capsys, present, left):
    tools()
    rendition(tmp_path / "a0", present)
    decoder(tmp_path, 10.0 * len(present if present != [0, 2, 3] else [2, 3]))
    heard = asr.Result("en", 1.0, [], [], 20.0, 1.0, 0.0, "m", "fake")
    monkeypatch.setattr(asr, "backend", lambda *a, **kw: SimpleNamespace(transcribe=lambda *a, **kw: heard))
    runner = cli.Runner(SimpleNamespace(asr_backend="fake", asr_model="m"))
    runner.transcribe(SimpleNamespace(root=tmp_path, main_audio=SimpleNamespace(dir="a0", language="en")))
    assert runner.asr_info.get("not_transcribed") == left
    named = ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in left or [])
    assert (named in capsys.readouterr().err) if left else ("not transcribed" not in capsys.readouterr().err)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg makes the file")
@pytest.mark.parametrize("name", ["a.mkv", "a.mp4", "a.ts"])
def test_a_healthy_files_late_sound_is_as_long_as_the_file_says(tmp_path, name):
    """The sound starts 5 s into the file: the length it is held against is the sound's alone."""
    path = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=15",
                    "-itsoffset", "5", "-f", "lavfi", "-i", "sine=d=10", "-map", "0:v", "-map", "1:a",
                    "-c:v", "mpeg4", "-c:a", "aac", str(path)], check=True)
    stream = original.audio_streams(original.probe(path))[0]
    assert stream.seconds == pytest.approx(10.0, abs=0.5)
    original.extract(path, stream, tmp_path / "a.wav")
    assert asr.wav_seconds(tmp_path / "a.wav") == pytest.approx(10.0, abs=0.5)
