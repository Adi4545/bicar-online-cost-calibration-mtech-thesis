"""Check illustrative traces and two structural counterexamples against Omega's code."""

from pathlib import Path
import argparse
import runpy

import numpy as np


def load_router(root, directory, file_name, function_name):
    path = root / "PROJECT_OMEGA_INFINITY" / directory / file_name
    return runpy.run_path(str(path))[function_name]


def teach_example(router):
    # Monetary unit is a cent throughout.
    q_hat = np.column_stack((np.full(5, 0.5), [0.85, 0.75, 0.91, 0.74, 0.62]))
    c_hat = np.tile([1.0, 2.0], (5, 1))
    bills = np.tile([1.0, 3.456], (5, 1))

    choose = router.__globals__["_pick_on_state"]
    calls = []

    def record_choice(*args):
        choice = choose(*args)
        calls.append((args[3], float(args[1][1]), "AB"[choice[0]]))
        return choice

    router.__globals__["_pick_on_state"] = record_choice
    expected = {"identity": (0.702, 12.368, "BBBAA"), "ewma_pm": (0.652, 9.912, "BABAA")}
    try:
        for mode, (quality, cost, choices) in expected.items():
            calls.clear()
            result = router(q_hat, c_hat, bills, q_hat, 2.0, eta=0.08, lambda_init=0.18,
                            use_reserve_guard=False, calibrator_mode=mode)
            chosen_calls = calls[::2] if mode == "ewma_pm" else calls.copy()
            assert "".join(row[2] for row in chosen_calls) == choices
            assert np.allclose([result["mean_quality"], result["total_cost"]], [quality, cost])
            print(f"Worked example, {mode}: {chosen_calls}, quality={quality}, total_cents={cost}")
    finally:
        router.__globals__["_pick_on_state"] = choose


def zero_switch_counterexample(router):
    q_hat = np.array([[0.9, 0.1], [0.9, 0.1], [0.2, 0.9], [0.9, 0.1]])
    c_hat = np.array([[0.5, 1.0], [0.1, 1.0], [0.1, 0.62], [0.05, 1.0]])
    bills = np.array([[0.0625, 1.0], [0.0625, 1.0], [0.0625, 0.62], [0.05, 1.0]])
    actual = [router(q_hat, c_hat, bills, q_hat, 0.2, eta=0.02, calibrator_mode=mode)
              for mode in ("identity", "ewma_pm")]
    assert all(result["total_switch_rate"] == 0 for result in actual)
    assert np.allclose([r["mean_quality"] for r in actual], [0.725, 0.900])
    assert np.allclose([r["total_cost"] for r in actual], [0.2375, 0.795])
    print(f"{router.__name__}: recorded switches=0 for both, quality 0.725 vs 0.900, cost 0.2375 vs 0.795")


def scale_counterexample(router):
    q_hat = np.tile([0.55, 0.90], (2, 1))
    c_hat = np.tile([0.20, 1.00], (2, 1))
    base = router(q_hat, c_hat, c_hat, q_hat, 0.50, eta=0.25,
                  use_reserve_guard=False, calibrator_mode="identity")
    true_only = router(q_hat, c_hat, 10*c_hat, q_hat, 5.0, eta=0.25,
                       use_reserve_guard=False, calibrator_mode="identity")
    both = router(q_hat, 10*c_hat, 10*c_hat, q_hat, 5.0, eta=0.25,
                  use_reserve_guard=False, calibrator_mode="identity")
    assert np.allclose([r["mean_quality"] for r in (base, true_only, both)], [0.725, 0.90, 0.725])
    assert np.isclose(both["total_cost"], 10*base["total_cost"])
    print("Scaling only actual bills and budget changes the choices. Unit scaling also adjusts estimates.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkout", type=Path, help="Path to checkout containing PROJECT_OMEGA_INFINITY")
    args = ap.parse_args()
    minimal = load_router(args.checkout, "07_FINAL_RESEARCH", "minimal_final_router.py", "run_minimal_router")
    repaired = load_router(args.checkout, "02_SCIENTIFIC_REPAIRS/src", "router_repaired.py", "run_repaired_router")
    teach_example(minimal)
    zero_switch_counterexample(minimal)
    zero_switch_counterexample(repaired)
    scale_counterexample(minimal)
