"""Generate the synthetic example files in examples/data/ (no real athlete data)."""
from pathlib import Path

from fpjump import synthetic as s

out = Path(__file__).parent / "data"

cmj = [s.split(s.cmj(v_to=v)[0], left=l, seed=i) for i, (v, l) in enumerate([(2.55, 0.50), (2.62, 0.51), (2.70, 0.49)])]
s.write_capstone_csv(out / "cmj_example.csv", cmj, blank_vf=(2, s.PLATES[1]))

dj = [s.split(s.dropjump(ct=ct, v_to=v)[0], seed=10 + i) for i, (ct, v) in enumerate([(0.24, 2.5), (0.27, 2.6), (0.38, 2.7)])]
s.write_capstone_csv(out / "dropjump_example.csv", dj)

imtp = [
    s.split(s.imtp(peak_net=1800), left=0.54, seed=20),                       # valid
    s.split(s.imtp(peak_net=1750, lean_N=65), left=0.55, seed=21),            # leaning on the bar
    s.split(s.imtp(peak_net=1700, dip_N=60), left=0.53, seed=22),             # pre-pull dip
]
s.write_capstone_csv(out / "imtp_example.csv", imtp)
print("written to", out)
