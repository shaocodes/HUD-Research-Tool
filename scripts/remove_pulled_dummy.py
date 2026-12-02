"""One-off clean-up: remove the dummy (sample) data that 'Get group's tagging' pulled in from Supabase.

Close the Studio first, then run:   python scripts/remove_pulled_dummy.py
Nothing is deleted: dummy files are moved to studio_data/_pulled_dummy_backup/<time>/.
Your own work (files ending in __local) and the sessions you registered are kept.
"""
import json
import shutil
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "studio_data" / "db"
BACKUP = ROOT / "studio_data" / "_pulled_dummy_backup" / time.strftime("%Y%m%d_%H%M%S")
log = ROOT / "raw" / "session_log.csv"
mine = set()
if log.exists():
    sl = pd.read_csv(log, dtype=str, keep_default_na=False)
    mine = {f"{p}_S{s}" for p, s in zip(sl["participant"], sl["session"])}


def move(f):
    dest = BACKUP / f.relative_to(DB)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(f), str(dest))
    print("moved  ", f.relative_to(DB))


for sub in ("tagsets", "codesets"):
    for f in (DB / sub).glob("*__sample.json"):
        move(f)
cb = DB / "codebook" / "main.json"
if cb.exists() and json.loads(cb.read_text(encoding="utf-8")).get("updated_at") == "2026-11-11T00:00:00Z":
    move(cb)
for f in (DB / "sessions").glob("*.json"):
    if f.stem.startswith("practice_"):
        continue
    d = json.loads(f.read_text(encoding="utf-8"))
    dummy_text = str(d.get("transcript_raw", "")).startswith("Participant: P")
    if f.stem not in mine:
        move(f)
    elif dummy_text:
        # a session you registered, but it picked up the sample's transcript and answers: keep it, clear those
        shutil.copy(f, (BACKUP / "sessions").mkdir(parents=True, exist_ok=True) or BACKUP / "sessions" / f.name)
        d.update(transcript_raw="", answers=[], duration_s=1200)
        f.write_text(json.dumps(d), encoding="utf-8")
        print("cleared", f.relative_to(DB), "(kept your video, removed the sample transcript and answers)")
print(f"\nDone. Backup in {BACKUP.relative_to(ROOT)}")
