"""Check the matrix bounds and constants in the Galerkin decay estimate."""
from fractions import Fraction as F
from pathlib import Path
import json
import verify_rational_independent as algebra

HERE = Path(__file__).resolve().parent


def main():
    source = HERE / "reduced_face_exact.json"
    raw = source.read_bytes()
    data = json.loads(raw, parse_float=F)
    P = [[F(value) for value in row] for row in data["V_Gram_exact"]]
    Q = [[F(value) for value in row] for row in data["derivative_Gram_exact"]]
    assert len(P) == 14 and len(Q) == 24 and F(data["delta"]) == F(1, 1000)
    lower_P = [[value - (F(1, 200) if i == j else 0) for j, value in enumerate(row)] for i, row in enumerate(P)]
    upper_P = [[(F(1, 2) if i == j else 0) - value for j, value in enumerate(row)] for i, row in enumerate(P)]
    lower_Q = [[value - (F(1, 500) if i == j else 0) for j, value in enumerate(row)] for i, row in enumerate(Q)]
    checks = {name: algebra.sylvester(matrix) for name, matrix in
              (("P_minus_I_over_200", lower_P), ("I_over_2_minus_P", upper_P), ("Q_minus_I_over_500", lower_Q))}
    assert all(check["positive_definite"] for check in checks.values())
    alpha, beta, gamma = F(1, 400), F(501, 1000), F(1, 1000)
    ratio, rate = beta / alpha, gamma / (4 * beta)
    scales = [F(value) for value in data["scale"]]
    assert all(value > 0 for value in scales)
    condition_number = max(scales) / min(scales)
    squared_prefactor = condition_number**2 * ratio
    assert ratio == F(1002, 5) and rate == F(1, 2004) and squared_prefactor < 34**2
    output = {
        "scope": "Spectral bounds and scaling constants for the continuous 12-term Galerkin model.",
        "matrix_checks": checks,
        "comparison_constants_exact": {"alpha": str(alpha), "beta": str(beta), "gamma": str(gamma),
                                       "L": str(ratio), "rate": str(rate), "physical_prefactor_upper": "34"},
        "condition_number_D_exact": str(condition_number),
        "squared_physical_prefactor_exact": str(squared_prefactor),
        "margin_below_34_squared_exact": str(F(34**2) - squared_prefactor),
        "result_used_in_manuscript": "||x(t)||_2 <= 34*exp(-t/2004)*||x(0)||_2, conditional on the separate stated norm-comparison proof and exact Lyapunov identities.",
        "all_passed": True,
    }
    (HERE / "exponential_constants_verification.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"all_passed": True, "matrix_positive_definite": {k: v["positive_definite"] for k, v in checks.items()},
                      "comparison_constants_exact": output["comparison_constants_exact"],
                      "physical_prefactor_strictly_below_34": True}, indent=2))


if __name__ == "__main__":
    main()
