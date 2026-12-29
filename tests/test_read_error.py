"""A read that fails halfway: ffmpeg ends with exit code 0 and says so (ffmpeg and ffprobe here
are scripts that do just that). And files that are whole or playable, made by ffmpeg, whose sound
is shorter than some figure says: none of them fails."""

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


def read_title(tmp_path: Path, path: Path | None = None) -> job.Title:
    t = job.Title(id="t", name="T", original=path or tmp_path / "original.mkv")
    ready = {"t": threading.Event()}
    job.read_ahead([t], tmp_path, None, ready)
    return t


@pytest.mark.parametrize("fault, why", [
    ({"said": SAID}, "Input/output error"),
    ({"said": "[matroska,webm @ 0x1] Read error"}, "Read error"),
    ({"probe_said": "original.mkv: Stale file handle\n"}, "Stale file handle"),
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


def test_sound_shorter_than_its_source_says_is_said_and_kept(tmp_path, tools, capsys):
    tools(seconds=30.0)
    assert read_title(tmp_path).error is None and (tmp_path / "t.wav").exists()
    assert "30.0 s of sound were taken out where the source says 60.0 s" in capsys.readouterr().err
    decoder(tmp_path, 25.0)
    asr.extract(rendition(tmp_path / "a0", [0, 1, 2, 3]), tmp_path / "a.wav")
    assert "25.0 s of sound were taken out where the source says 40.0 s" in capsys.readouterr().err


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


real = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg makes the file")


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def movie(path: Path, *more: str, picture: int = 60, sound: int = 60, codec: str = "aac") -> Path:
    ffmpeg("-f", "lavfi", "-i", f"color=c=black:s=64x64:d={picture}", "-f", "lavfi", "-i", f"sine=d={sound}",
           "-c:v", "mpeg4", "-c:a", codec, *more, path)
    return path


def taken(path: Path) -> float:
    """The seconds of sound read_ahead takes out of the file, which must not fail."""
    t = read_title(path.parent, path)
    assert t.error is None
    return asr.wav_seconds(t.wav)


@real
@pytest.mark.parametrize("name", ["a.mkv", "a.mp4", "a.ts"])
def test_late_sound_is_held_against_its_own_length(tmp_path, capsys, name):
    path = tmp_path / name
    ffmpeg("-f", "lavfi", "-i", "color=c=black:s=64x64:d=15", "-itsoffset", "5", "-f", "lavfi", "-i", "sine=d=10",
           "-map", "0:v", "-map", "1:a", "-c:v", "mpeg4", "-c:a", "aac", path)
    assert original.audio_streams(original.probe(path))[0].seconds == pytest.approx(10.0, abs=0.5)
    original.extract(path, original.audio_streams(original.probe(path))[0], tmp_path / "a.wav")
    assert "taken out" not in capsys.readouterr().err


@real
def test_sound_shorter_than_the_picture_without_duration_tags(tmp_path):
    path = movie(tmp_path / "original.mkv", sound=50)
    path.write_bytes(path.read_bytes().replace(b"DURATION", b"XURATION"))  # ffmpeg always writes the tags
    assert not [k for s in original.probe(path)["streams"] for k in s.get("tags", {}) if "DURATION" in k.upper()]
    assert taken(path) == pytest.approx(50.0, abs=0.5)


@real
def test_a_cut_file_that_keeps_its_longer_sources_duration_tag(tmp_path, capsys):
    whole = movie(tmp_path / "whole.mkv", "-metadata:s:a", "DURATION-eng=00:01:00.000000000")
    path = tmp_path / "original.mkv"
    ffmpeg("-i", whole, "-t", "30", "-map", "0", "-c", "copy", path)
    assert taken(path) == pytest.approx(30.0, abs=0.5)
    assert "taken out" not in capsys.readouterr().err  # the file's own tag, not the one left over


GAP = ("-af", "aselect='not(between(t,20,28))'")


@real
@pytest.mark.parametrize("name", ["original.mkv", "original.mp4", "original.ts"])
def test_sound_with_a_gap_in_its_timestamps(tmp_path, name):
    assert taken(movie(tmp_path / name, *GAP)) == pytest.approx(52.0, abs=0.5)


@real
def test_a_rendition_with_a_gap_in_its_timestamps(tmp_path):
    ffmpeg("-f", "lavfi", "-i", "sine=d=60", *GAP, "-c:a", "aac", "-f", "hls", "-hls_time", "10",
           "-hls_playlist_type", "vod", "-hls_segment_type", "fmp4", tmp_path / "playlist.m3u8")
    asr.extract(tmp_path, tmp_path / "a.wav")
    assert asr.wav_seconds(tmp_path / "a.wav") == pytest.approx(52.0, abs=0.5)


@real
def test_a_damaged_file_that_still_plays(tmp_path):
    path = movie(tmp_path / "original.mkv", codec="ac3")
    data = bytearray(path.read_bytes())
    data[len(data) // 2:len(data) // 2 + len(data) // 15] = bytes(len(data) // 15)
    path.write_bytes(data)
    assert 45.0 < taken(path) < 57.0
