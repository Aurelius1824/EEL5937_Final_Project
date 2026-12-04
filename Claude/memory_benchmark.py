"""Stim + PyMatching surface-code memory experiment (v2).

For each distance: sample syndromes once (timed), decode the SAME syndromes several
times (timed separately), and report logical failure, latency, throughput.
Writes: results.json, results_table.md/.csv/.png, runtime_scaling.png

Usage: python memory_benchmark.py --distances 3 7 17 --p 0.002 --shots 1000000 1000000 200000 --repeats 5
"""
import argparse, json, math, platform, time
import numpy as np, stim, pymatching
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def wilson(k, n, z=1.96):
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def build(d, p):  # rotated surface code, Z-basis memory, d rounds, circuit-level depolarizing noise
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
        after_clifford_depolarization=p, after_reset_flip_probability=p,
        before_measure_flip_probability=p, before_round_data_depolarization=p)

def run(d, p, shots, repeats, seed, loop_shots):
    circ = build(d, p); nd = circ.num_detectors
    dem = circ.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    sampler = circ.compile_detector_sampler(seed=seed)
    t0 = time.perf_counter(); det, obs = sampler.sample(shots, separate_observables=True, bit_packed=True)
    sample_s = time.perf_counter() - t0
    matching.decode_batch(det[:1000], bit_packed_shots=True, bit_packed_predictions=True)  # warm-up
    runs, fails = [], None
    for _ in range(repeats):  # identical inputs every repeat
        t0 = time.perf_counter()
        pred = matching.decode_batch(det, bit_packed_shots=True, bit_packed_predictions=True)
        runs.append(time.perf_counter() - t0)
        f = int(np.count_nonzero(np.any(pred != obs, axis=1)))
        assert fails is None or f == fails, "decoder output changed between repeats"
        fails = f
    sub = np.unpackbits(det[:loop_shots], axis=1, bitorder="little")[:, :nd]  # per-shot loop vs batch
    t0 = time.perf_counter(); loop_pred = np.array([matching.decode(s) for s in sub]); loop_s = time.perf_counter() - t0
    assert np.array_equal(loop_pred.reshape(-1), matching.decode_batch(sub).reshape(-1)), "loop and batch disagree"
    med = float(np.median(runs)); lo, hi = wilson(fails, shots)
    return dict(distance=d, rounds=d, p=p, detectors=nd, shots=shots, failures=fails, ler=fails / shots, ci95=[lo, hi],
        sample_s=sample_s, sample_us_per_shot=1e6 * sample_s / shots, decode_s_runs=runs, decode_s_median=med,
        decode_us_per_shot=1e6 * med / shots, decode_us_per_round=1e6 * med / shots / d,
        decode_us_per_detector=1e6 * med / shots / nd, shots_per_s=shots / med,
        loop_us_per_shot=1e6 * loop_s / loop_shots, spread_pct=100 * (max(runs) - min(runs)) / med)

def table(rows):
    hdr = ["Distance d", "Detectors", "Shots", "Logical failures", "Logical error rate (95% CI)",
           "Decode µs/shot", "Decode µs/round", "Batch shots/s", "Sampling µs/shot", "Python loop µs/shot"]
    body = []
    for r in rows:
        body.append([str(r["distance"]), f"{r['detectors']:,}", f"{r['shots']:,}", f"{r['failures']:,}",
            f"{r['ler']:.2e}  [{r['ci95'][0]:.1e}, {r['ci95'][1]:.1e}]", f"{r['decode_us_per_shot']:.2f}",
            f"{r['decode_us_per_round']:.3f}", f"{r['shots_per_s']:,.0f}", f"{r['sample_us_per_shot']:.2f}", f"{r['loop_us_per_shot']:.2f}"])
    return hdr, body

def scaling(rows):
    N = np.array([r["detectors"] for r in rows], float); T = np.array([r["decode_us_per_shot"] for r in rows])
    a, b = np.polyfit(np.log(N), np.log(T), 1); return a, b, N, T

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", type=int, nargs="+", default=[3, 7, 17]); ap.add_argument("--p", type=float, default=0.002)
    ap.add_argument("--shots", type=int, nargs="+", default=[1000000, 1000000, 200000]); ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=12345); ap.add_argument("--loop-shots", type=int, default=5000); a = ap.parse_args()
    shots = a.shots * len(a.distances) if len(a.shots) == 1 else a.shots
    env = dict(stim=stim.__version__, pymatching=pymatching.__version__, numpy=np.__version__, python=platform.python_version(), machine=platform.machine())
    rows = [run(d, a.p, s, a.repeats, a.seed, a.loop_shots) for d, s in zip(a.distances, shots)]
    slope, icpt, N, T = scaling(rows)
    json.dump(dict(env=env, p=a.p, loglog_slope=slope, rows=rows), open("results.json", "w"), indent=2)
    hdr, body = table(rows)
    md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in body)
    open("results_table.md", "w").write(md + "\n"); print(md)
    open("results_table.csv", "w").write(",".join(f'"{h}"' for h in hdr) + "\n" + "\n".join(",".join(f'"{c}"' for c in r) for r in body) + "\n")
    # --- table image for slides
    fig, ax = plt.subplots(figsize=(16, 2.6 + 0.5 * len(rows)), dpi=200); ax.axis("off")
    tb = ax.table(cellText=body, colLabels=hdr, loc="center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(11); tb.scale(1, 2.2)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor("#c9d1da")
        if i == 0: c.set_facecolor("#1B3A5C"); c.get_text().set_color("white"); c.get_text().set_fontweight("bold")
        else: c.set_facecolor("#F4F6F8" if i % 2 else "white")
    ax.set_title(f"Rotated surface code memory, p = {a.p:.1%}, d rounds, PyMatching {pymatching.__version__}, single core", fontsize=13, pad=8)
    fig.savefig("results_table.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    # --- scaling figure
    fig, (A, B) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=200)
    A.loglog(N, T, "o-", color="#0B7A70", lw=2.5, ms=10, label="measured (median of %d runs)" % a.repeats)
    xs = np.array([N.min() * 0.8, N.max() * 1.25])
    A.loglog(xs, T[0] * (xs / N[0]), "--", color="#7a8795", label="linear reference (slope 1)")
    A.loglog(xs, T[0] * (xs / N[0]) ** 2, ":", color="#D9503F", label="quadratic reference (slope 2)")
    for r in rows: A.annotate(f"d={r['distance']}", (r["detectors"], r["decode_us_per_shot"]), textcoords="offset points", xytext=(8, -14), fontsize=12)
    A.set_xlabel("Problem size: detectors per shot"); A.set_ylabel("Decode time per shot (µs)")
    A.set_title(f"Fitted log-log slope = {slope:.2f}"); A.legend(); A.grid(True, which="both", alpha=0.25)
    B.bar([f"d={r['distance']}" for r in rows], [r["decode_us_per_detector"] * 1000 for r in rows], color="#0B7A70")
    B.set_ylabel("Decode time per detector (ns)"); B.set_title("Cost per detector (flat = linear scaling)")
    for i, r in enumerate(rows): B.text(i, r["decode_us_per_detector"] * 1000, f"{r['decode_us_per_detector']*1000:.1f}", ha="center", va="bottom", fontsize=12)
    B.set_ylim(0, 1.25 * max(r["decode_us_per_detector"] for r in rows) * 1000)
    fig.suptitle(f"PyMatching decode time vs surface-code size (p = {a.p:.1%}, 1 core)", fontsize=15); fig.tight_layout(); fig.savefig("runtime_scaling.png", facecolor="white")
    print(f"\nLog-log slope of decode time per shot vs detectors: {slope:.2f} (1.0 = exactly linear) over {len(rows)} distances")
    print("Decode ns per detector:", ", ".join(f"d={r['distance']}: {r['decode_us_per_detector']*1000:.1f}" for r in rows))
    print("Run-to-run spread (max-min)/median:", ", ".join(f"d={r['distance']}: {r['spread_pct']:.0f}%" for r in rows))
