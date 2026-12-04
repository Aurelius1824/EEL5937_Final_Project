import time
import numpy as np
import stim
import pymatching

def run_memory_experiment(distance: int, physical_error_rate: float, num_shots: int, seed: int = 42):
    rounds = distance
    # 1. Generate rotated surface code memory circuit in Z basis with circuit-level depolarizing noise
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        rounds=rounds,
        distance=distance,
        after_clifford_depolarization=physical_error_rate,
        after_reset_flip_probability=physical_error_rate,
        before_measure_flip_probability=physical_error_rate,
        before_round_data_depolarization=physical_error_rate,
    )

    # 2. Extract the Detector Error Model (DEM) and build the PyMatching v2 (Sparse Blossom) decoder
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)

    # 3. Sample syndromes and actual logical observables using Stim (timed separately!)
    sampler = circuit.compile_detector_sampler(seed=seed)
    t0_sample = time.perf_counter()
    syndromes, actual_observables = sampler.sample(
        shots=num_shots, separate_observables=True
    )
    sampling_time_s = time.perf_counter() - t0_sample

    # 4. Decode using PyMatching v2 batch decoding (timed separately!)
    t0_decode = time.perf_counter()
    predicted_observables = matcher.decode_batch(syndromes)
    decoding_time_s = time.perf_counter() - t0_decode

    # 5. Compute Logical Error Rate & Uncertainty
    num_errors = int(np.sum(np.any(predicted_observables != actual_observables, axis=1)))
    logical_error_rate = num_errors / num_shots
    std_err = np.sqrt(logical_error_rate * (1.0 - logical_error_rate) / num_shots)

    # 6. Compute Latency and Throughput metrics
    latency_us_per_shot = (decoding_time_s * 1e6) / num_shots
    latency_us_per_round = latency_us_per_shot / rounds
    throughput_shots_per_sec = num_shots / decoding_time_s

    return {
        "distance": distance,
        "rounds": rounds,
        "num_detectors": circuit.num_detectors,
        "num_qubits": circuit.num_qubits,
        "num_shots": num_shots,
        "num_errors": num_errors,
        "logical_error_rate": logical_error_rate,
        "std_err": std_err,
        "sampling_time_s": sampling_time_s,
        "decoding_time_s": decoding_time_s,
        "latency_us_per_shot": latency_us_per_shot,
        "latency_us_per_round": latency_us_per_round,
        "throughput_shots_per_sec": throughput_shots_per_sec,
    }

if __name__ == "__main__":
    p_noise = 0.002   # 0.2% circuit-level noise (well below the ~0.71% surface code threshold)
    shots = 50_000
    distances = [5, 9]

    print(f"=== Stim + PyMatching v2 (Sparse Blossom) Surface Code Memory Demo ===")
    print(f"Noise model: Circuit-level depolarizing (p = {p_noise*100:.2f}%), Shots = {shots:,}\n")

    header = (
        f"{'Dist (d)':<9} | {'Qubits':<7} | {'Detectors':<10} | "
        f"{'Logical Failure Rate':<22} | {'Sample (s)':<10} | {'Decode (s)':<10} | "
        f"{'Latency/Round':<15} | {'Batch Throughput'}"
    )
    print(header)
    print("-" * len(header))

    for d in distances:
        res = run_memory_experiment(distance=d, physical_error_rate=p_noise, num_shots=shots)
        ler_str = f"{res['logical_error_rate']:.5f} ± {res['std_err']:.5f}"
        print(
            f"d = {res['distance']:<5} | "
            f"{res['num_qubits']:<7} | "
            f"{res['num_detectors']:<10} | "
            f"{ler_str:<22} | "
            f"{res['sampling_time_s']:<10.4f} | "
            f"{res['decoding_time_s']:<10.4f} | "
            f"{res['latency_us_per_round']:>8.3f} us/rnd | "
            f"{res['throughput_shots_per_sec']:>10,.0f} shots/s"
        )