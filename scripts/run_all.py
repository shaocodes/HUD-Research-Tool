"""Run the whole pipeline in order:  python scripts/run_all.py

clean.py must succeed. The later steps need data that may not be entered yet (transcripts, gaze files,
both sessions of a participant), so if one of them fails the run says so and carries on with the rest.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
waiting = []
for step in ["clean.py", "clean_transcripts.py", "gaze.py", "keywords.py", "analyze.py"]:
    print(f"\n=== {step} ===", flush=True)
    r = subprocess.run([sys.executable, str(HERE / step)])
    if r.returncode:
        if step == "clean.py":
            sys.exit(r.returncode)
        waiting.append(step)
        print(f"! {step} could not finish yet, most likely because its data is not complete. Carrying on.", flush=True)
if waiting:
    print("\nFinished with gaps: " + ", ".join(waiting) + " will run once the missing data is in "
          "(interview transcripts, gaze files, and both sessions per participant). Cleaned data is in clean/.")
else:
    print("\nAll steps finished.")
