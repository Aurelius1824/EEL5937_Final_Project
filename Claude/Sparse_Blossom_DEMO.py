"""Stim + PyMatching surface-code memory experiment.

Compares two code distances on: logical failure rate, decoding time per shot,
decoding time per round, and batch throughput. Sampling and decoding are timed
separately. Same seed -> identical syndromes for every repeat.

Usage: python memory_benchmark.py --distances 3 7 --p 0.005 --shots 200000 --repeats 5
"""
import argparse, json, math, platform, time
import numpy as np, stim, pymatching

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def build(d, p):
    # Rotated surface code, Z-basis memory, d rounds, circuit-level depolarizing noise
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d,
        after_clifford_depolarization=p, after_reset_flip_probability=p,
        before_measure_flip_probability=p, before_round_data_depolarization=p)

def run(d, p, shots, repeats, seed, loop_shots):
    circ = build(d, p)
    dem = circ.detector_error_model(decompose_errors=True)
    t0 = time.perf_counter(); matching = pymatching.Matching.from_detector_error_model(dem)
    build_s = time.perf_counter() - t0
    sampler = circ.compile_detector_sampler(seed=seed)
    # Sample once (timed), reuse identical inputs for every decoding repeat
    t0 = time.perf_counter(); det, obs = sampler.sample(shots, separate_observables=True)
    sample_s = time.perf_counter() - t0
    dec_times, fails = [], None
    matching.decode_batch(det[:1000])  # warm-up, not timed
    for _ in range(repeats):
        t0 = time.perf_counter(); pred = matching.decode_batch(det); dec_times.append(time.perf_counter() - t0)
        f = int(np.count_nonzero(np.any(pred != obs, axis=1)))
        assert fails is None or f == fails, "decoder output changed between repeats"
        fails = f
    # Per-shot loop on a subset, to contrast latency with batch throughput; results must match
    sub = det[:loop_shots]; t0 = time.perf_counter()
    loop_pred = np.array([matching.decode(s) for s in sub]); loop_s = time.perf_counter() - t0
    batch_sub = matching.decode_batch(sub)
    assert np.array_equal(loop_pred.reshape(batch_sub.shape), batch_sub), "loop and batch disagree"
    lo, hi = wilson(fails, shots); med = float(np.median(dec_times))
    return dict(distance=d, rounds=d, p=p, shots=shots, detectors=circ.num_detectors, dem_errors=dem.num_errors,
                graph_build_s=build_s, sample_s=sample_s, sample_us_per_shot=1e6 * sample_s / shots,
                failures=fails, logical_error_rate=fails / shots, ci95=[lo, hi],
                decode_s_runs=dec_times, decode_s_median=med, decode_s_spread=[min(dec_times), max(dec_times)],
                decode_us_per_shot=1e6 * med / shots, decode_us_per_round=1e6 * med / shots / d,
                batch_shots_per_s=shots / med, loop_us_per_shot=1e6 * loop_s / loop_shots, loop_shots=loop_shots,
                loop_vs_batch_identical=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", type=int, nargs=2, default=[3, 7]); ap.add_argument("--p", type=float, default=0.005)
    ap.add_argument("--shots", type=int, default=200000); ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=12345); ap.add_argument("--loop-shots", type=int, default=5000)
    ap.add_argument("--out", default="results.json"); a = ap.parse_args()
    env = dict(stim=stim.__version__, pymatching=pymatching.__version__, numpy=np.__version__,
               python=platform.python_version(), machine=platform.machine(), platform=platform.platform())
    rows = [run(d, a.p, a.shots, a.repeats, a.seed, a.loop_shots) for d in a.distances]
    json.dump(dict(env=env, rows=rows), open(a.out, "w"), indent=2)
    print(env)
    print(f"{'d':>2} {'LER':>10} {'95% CI':>22} {'dec us/shot':>12} {'dec us/round':>13} {'shots/s':>10} {'sample us/shot':>15} {'loop us/shot':>13}")
    for r in rows:
        print(f"{r['distance']:>2} {r['logical_error_rate']:>10.2e} [{r['ci95'][0]:.2e},{r['ci95'][1]:.2e}] "
              f"{r['decode_us_per_shot']:>12.2f} {r['decode_us_per_round']:>13.3f} {r['batch_shots_per_s']:>10.0f} "
              f"{r['sample_us_per_shot']:>15.2f} {r['loop_us_per_shot']:>13.2f}")
