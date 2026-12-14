"""ALBA loader: read the manifest, verify files, and load an item's audio or video.

    from alba_load import ALBA
    alba = ALBA("/path/to/alba")                  # folder holding manifest/ and media/
    df = alba.manifest(service="swa")             # one row per item (pandas DataFrame)
    alba.verify(service="swa")                    # checks every file's SHA-1 against the manifest
    audio = alba.audio(df.video_id.iloc[0])       # mono 16 kHz float32 numpy array (needs ffmpeg)
    path = alba.video_path(df.video_id.iloc[0])   # path of the item's video file, or None

Requires: pandas, pyarrow, numpy; ffmpeg on the PATH for audio().
"""
from __future__ import annotations
import hashlib, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

AVAILABLE = ("archived", "recovered_wayback")


class ALBA:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.media = self.root / "media"
        self._m = None

    def manifest(self, service: str | None = None, available_only: bool = True, with_spoken: bool = True) -> pd.DataFrame:
        """the release manifest; available_only drops items VOA no longer serves (they stay listed in the full manifest)"""
        if self._m is None:
            m = pd.read_parquet(self.root / "manifest" / "video_manifest.parquet")
            sp = self.root / "manifest" / "spoken_lid.parquet"
            if with_spoken and sp.exists():
                cols = ["video_id", "spoken_lang", "p", "lid2", "p2", "lid_w2", "spoken_group"]
                s = pd.read_parquet(sp)
                m = m.merge(s[[c for c in cols if c in s]].rename(columns={"p": "spoken_p", "lid2": "spoken_lang2", "p2": "spoken_p2"}),
                            on="video_id", how="left")
            self._m = m
        m = self._m[self._m.keep] if "keep" in self._m else self._m
        if available_only: m = m[m.availability.isin(AVAILABLE)]
        if service: m = m[m.service == service]
        return m.reset_index(drop=True)

    def _row(self, video_id: str) -> pd.Series:
        r = self.manifest(available_only=False)
        r = r[r.video_id == video_id]
        if not len(r): raise KeyError(f"{video_id} not in manifest")
        return r.iloc[0]

    def video_path(self, video_id: str) -> Path | None:
        r = self._row(video_id)
        if isinstance(r.get("video_file"), str): return self.media / r.video_file          # long programmes
        if str(r.get("kind")) in ("video", "video_no_audio") and isinstance(r.get("file"), str): return self.media / r.file
        return None

    def audio(self, video_id: str, start_s: float = 0.0, duration_s: float | None = None, sr: int = 16000) -> np.ndarray:
        """decodes the item's audio (Opus for long programmes, the video's soundtrack otherwise) to mono float32"""
        r = self._row(video_id)
        if str(r.get("kind")) == "video_no_audio": raise ValueError(f"{video_id} has no audio track")
        f = self.media / r.file
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(start_s)]
        if duration_s: cmd += ["-t", str(duration_s)]
        cmd += ["-i", str(f), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
        p = subprocess.run(cmd, capture_output=True)
        if p.returncode: raise RuntimeError(f"ffmpeg could not decode {f}: {p.stderr.decode(errors='replace')[-200:]}")
        return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0

    def verify(self, service: str | None = None) -> pd.DataFrame:
        """SHA-1 of every file against the manifest; returns the rows that are missing or differ"""
        bad = []
        for r in self.manifest(service=service).itertuples():
            for col_f, col_h in (("file", "sha1"), ("video_file", "video_sha1")):
                fn, h = getattr(r, col_f, None), getattr(r, col_h, None)
                if not isinstance(fn, str) or not isinstance(h, str): continue
                p = self.media / fn
                if not p.exists(): bad.append((r.video_id, fn, "missing")); continue
                d = hashlib.sha1()
                with open(p, "rb") as fh:
                    for b in iter(lambda: fh.read(1 << 20), b""): d.update(b)
                if d.hexdigest() != h: bad.append((r.video_id, fn, "checksum differs"))
        res = pd.DataFrame(bad, columns=["video_id", "file", "problem"])
        print(f"verified {service or 'all services'}: {len(res)} problem(s)")
        return res
