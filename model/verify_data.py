"""Check paired initial states, trajectory statistics and periodic orbits."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def close(left, right):
    return math.isclose(float(left), float(right), rel_tol=2e-14, abs_tol=1e-14)


def main():
    design = json.loads((HERE / "sampled_confirmation_design.json").read_text())
    rows = [json.loads(line) for line in (HERE / "sampled_confirmation_512.jsonl").read_text().splitlines()]
    lookup = {(r["cohort"], r["method"], r["initial_id"], r["dt"]): r for r in rows}
    assert len(rows) == len(lookup) == 512
    expected = {(cohort, method, initial["id"], dt)
                for cohort, data in design["cohorts"].items()
                for method in ("full34", "sparse12")
                for initial in data["initials"] for dt in (.01, .005)}
    assert set(lookup) == expected
    half_step_max = {m: 0. for m in ("state_cost", "control_cost", "u_peak")}
    for cohort, data in design["cohorts"].items():
        for initial in data["initials"]:
            for method in ("full34", "sparse12"):
                coarse, fine = [lookup[(cohort, method, initial["id"], dt)] for dt in (.01, .005)]
                for row in (coarse, fine):
                    assert row["x0"] == initial["x0"]
                    assert row["settings"] == data["settings"][0] and row["T"] == 400.
                    assert row["metrics"]["status"] == "ok" and row["settled_T400"]
                for metric in half_step_max:
                    error = abs(coarse["metrics"][metric] - fine["metrics"][metric]) / max(abs(fine["metrics"][metric]), 1e-10)
                    half_step_max[metric] = max(half_step_max[metric], error)
                    assert error < .005
    with (HERE / "sampled_pairs_128.csv").open() as handle:
        pairs = list(csv.DictReader(handle))
    assert len(pairs) == len({(r["cohort"], r["initial_id"]) for r in pairs}) == 128
    summaries = {}
    for pair in pairs:
        key = pair["cohort"], pair["initial_id"]
        assert pair["dt"] == "0.005" and pair["h"] == "0.05" and pair["T"] == "400.0"
        for method, prefix in (("full34", "full"), ("sparse12", "sparse12")):
            row = lookup[(key[0], method, key[1], .005)]
            assert pair[f"{prefix}_status"] == row["metrics"]["status"]
            assert pair[f"{prefix}_settled_T400"] == str(row["settled_T400"])
            for index in range(4):
                assert close(pair[f"x0_{index+1}"], row["x0"][index])
            for metric in ("state_cost", "control_cost", "u_peak", "settling_time"):
                assert close(pair[f"{prefix}_{metric}"], row["metrics"][metric])
        for metric, cap in design["cohorts"][key[0]]["criteria"].items():
            value = float(pair[f"sparse12_{metric}"]) / float(pair[f"full_{metric}"])
            assert close(pair[f"ratio_{metric}"], value) and value <= cap
        assert pair["passes_paired_tolerances"] == "True"
    for cohort in design["cohorts"]:
        batch = [r for r in pairs if r["cohort"] == cohort]
        summaries[cohort] = {metric: {
            "ratio_of_means": sum(float(r[f"sparse12_{metric}"]) for r in batch) / sum(float(r[f"full_{metric}"]) for r in batch),
            "maximum_paired_ratio": max(float(r[f"ratio_{metric}"]) for r in batch)}
            for metric in ("state_cost", "control_cost", "u_peak")}
    orbit_source = json.loads((HERE / "pair_eta_intervention.json").read_text())
    orbit_lookup = {(c["pair_multiplier"], r["eta"]): r for c in orbit_source["cases"] for r in c["cases"]}
    with (HERE / "periodic_orbits_93.csv").open() as handle:
        orbits = list(csv.DictReader(handle))
    assert len(orbit_lookup) == len(orbits) == 93
    assert len({(r["chi"], r["eta"]) for r in orbits}) == 93
    for entry in orbits:
        row = orbit_lookup[(float(entry["chi"]), float(entry["eta"]))]
        for field in ("period", "nontrivial_floquet_radius", "neutral_multiplier_error"):
            assert close(entry[field], row[field])
        for field in ("mean_state_cost", "mean_actual_u_squared", "peak_actual_u", "independent_period_closure"):
            assert close(entry[field], row["metrics"][field])
        assert json.loads(entry["floquet_multipliers_real_imag"]) == row["floquet_multipliers"]
        assert entry["status"] == row["status"] and entry["orbitally_stable"] == str(row["orbitally_stable"])
        assert row["orbitally_stable"]
    print(json.dumps({"all_passed": True, "sampled_rows": len(rows), "paired_initial_states": len(pairs),
                      "periodic_orbits": len(orbits), "half_step_max_relative_errors": half_step_max,
                      "sampled_table_recomputed": summaries}, indent=2))


if __name__ == "__main__":
    main()
