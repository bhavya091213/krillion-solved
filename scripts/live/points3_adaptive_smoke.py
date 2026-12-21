"""Smoke / equivalence test of points3_adaptive_play.next_guess against the simulator (no site contact).

For N dev prompts a points3-style result dict is rebuilt from the kept candidates (rule-weighted P, norms,
neighbours recomputed leave-one-prompt-out), the round is played through start() / next_guess() with the true
accept / reject as replies, and the outcome is compared with points3_adaptive_core.simulate on the same prompt.
Also checks the recomputed neighbour membership against prov.npz and reports compute time per call.

    python scripts/live/points3_adaptive_smoke.py [N]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import config as K  # noqa: E402
import candidates as C  # noqa: E402
import history as H  # noqa: E402
import points3_adaptive_core as AC  # noqa: E402
import points3_adaptive_play as AP  # noqa: E402
import points3_adaptive_rows as AR  # noqa: E402

TIER_NAMES = ("plankton", "tooclever", "schooler", "rare", "deepcut", "krillion")


def main(n: int) -> None:
    pack = H.load()
    pemb = np.load(K.DATA / "emb_prompts.npy")
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    D = AR.load_all()
    idx = np.linspace(0, len(D["p"]) - 1, n).astype(int)
    agree = mem_ok = 0
    t_start, t_step, steps = [], [], 0
    for mode in ("src", "learned"):
        for i in idx.tolist():
            pr = AR.prompt(i)
            p = int(D["p"][i])
            lo, hi = D["ptr"][i], D["ptr"][i + 1]
            nb, nbs = C.neighbour_prompts(pack, pemb, pemb[p].copy(), K.K_PROMPTS, p)
            r = dict(P=pr.Q, norms=D["norm"][lo:hi], answers=[f"a{j}" for j in range(hi - lo)], neighbours=nb,
                     neighbour_sims=nbs, fail=~pr.ok)
            for T in (6, 16, 30):
                t0 = time.perf_counter()
                st = AP.start(r, pack, emb, T, mode)
                if T == 16:  # round trip through dump / load, as play.py would use it
                    path = K.LIVE / "points3" / "adaptive" / "smoke_state.npz"
                    AP.dump({"p1": AP.prepare(r, pack, emb, T)}, path)
                    st = AP.start_from(AP.load(path)["p1"], mode)
                t_start.append(time.perf_counter() - t0)
                if mode == "src" and T == 6:
                    mem_ok += int(np.array_equal(AP._membership(pack, nb, D["norm"][lo:hi]), D["mem"][lo:hi]))
                reply, res = None, (-1, 0)
                for k in range(T):
                    g = AP.next_guess(st, reply)
                    if g is None:
                        break
                    j = int(g[1:])
                    tier = int(pr.t[j])
                    reply = "rejected" if tier < 0 else TIER_NAMES[tier]
                    if tier >= 0:
                        res = (tier, k + 1)
                assert AP.next_guess(st, reply) is None
                t_step += st["ms"]
                steps += len(st["ms"])
                upd = (AC.make_source_factor(AP.src_factor(T)) if mode == "src"
                       else AC.make_learned(AP._booster()))
                agree += int(res == AC.simulate(pr, T, upd))
    total = 2 * 3 * len(idx)
    print(f"outcome agreement play vs simulator: {agree}/{total}; membership match {mem_ok}/{len(idx)}")
    print(f"start(): mean {1000 * np.mean(t_start):.1f} ms, max {1000 * np.max(t_start):.1f} ms; "
          f"next_guess: mean {np.mean(t_step):.2f} ms, p99 {np.percentile(t_step, 99):.2f} ms, "
          f"max {np.max(t_step):.2f} ms over {steps} calls")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
