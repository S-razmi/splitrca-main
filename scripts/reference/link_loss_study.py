"""Link-loss test: how much the central result drops when agents cannot build some links.
Usage: python link_loss_study.py <results dir>   (needs agent_protocol_study.py in the same folder)"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pathlib import Path
import numpy as np, pandas as pd
import agent_protocol_study as P
S = [s for s in P.load(Path(sys.argv[1] if len(sys.argv) > 1 else "temp/pagerank_gating_study/results")) if s["fold"] != "fold0"]
a5 = P.avg5; ac1 = P.ac1
def score(S2, tag):
    d = pd.DataFrame([dict(dataset=s["dataset"], net=s["net"], r=P.rank_of(P.central(s), s["z"], s["root"]), l=P.rank_of(s["z"], s["z"], s["root"])) for s in S2])
    return f"{tag:44s} all {P.macro(d,'r',a5):.3f} / {P.macro(d,'r',ac1):.3f} | network {P.macro(d[d.net],'r',a5):.3f} / {P.macro(d[d.net],'r',ac1):.3f} | other {P.macro(d[~d.net],'r',a5):.3f} / {P.macro(d[~d.net],'r',ac1):.3f}"
d0 = pd.DataFrame([dict(dataset=s["dataset"], net=s["net"], l=P.rank_of(s["z"], s["z"], s["root"])) for s in S])
print(f"{'no links at all (anomaly ranking)':44s} all {P.macro(d0,'l',a5):.3f} / {P.macro(d0,'l',ac1):.3f} | network {P.macro(d0[d0.net],'l',a5):.3f} / {P.macro(d0[d0.net],'l',ac1):.3f}")
print(score(S, "all links (as reported)"))
for q in (0.1, 0.25, 0.5):
    res = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        S2 = [dict(s, edges=[e for e in s["edges"] if rng.random() >= q]) for s in S]
        res.append(score(S2, f"each link unknown with chance {q} (seed {seed})"))
    print("\n".join(res))
# links whose callee the caller cannot name: drop every link into a random share of callee pods
for q in (0.25, 0.5):
    rng = np.random.default_rng(0)
    S2 = []
    for s in S:
        hidden = {v for v in range(s["n"]) if rng.random() < q}
        S2.append(dict(s, edges=[e for e in s["edges"] if e[1] not in hidden]))
    print(score(S2, f"callee unknown for {int(q*100)}% of pods"))
S2 = [dict(s, edges=[e for e in s["edges"] if s["root"] not in (e[0], e[1])]) for s in S]
print(score(S2, "every link that touches the cause unknown"))
S2 = [dict(s, edges=[e for e in s["edges"] if e[1] != s["root"]]) for s in S]
print(score(S2, "links into the cause unknown (cause as callee)"))
