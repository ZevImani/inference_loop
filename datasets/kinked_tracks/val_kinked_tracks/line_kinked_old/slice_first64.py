import numpy as np
from pathlib import Path

src = Path(__file__).parent / "all_line_kinked_tracks.npz"
dst = Path(__file__).parent / "line_kinked_tracks_64.npz"

d = np.load(src)
np.savez(dst, **{k: d[k][:64] for k in d.keys()})
print(f"Saved {dst} with 64 events")
