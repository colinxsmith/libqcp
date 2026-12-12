#!/usr/bin/env python3
"""Read a compact QCP JSON problem and solve it through the SWIG interface."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.append("/home/colin/libqcp")

import qcp


def expand_vector(spec, length, name):
    if isinstance(spec, list):
        values = [float(value) for value in spec]
    elif isinstance(spec, dict) and "fill" in spec:
        values = [float(spec["fill"])] * length
        for index, value in spec.get("overrides", {}).items():
            index = int(index)
            if index < 0 or index >= length:
                raise ValueError(f"{name} override index {index} is out of range")
            values[index] = float(value)
    else:
        raise ValueError(f"{name} must be a list or a fill/overrides object")

    if len(values) != length:
        raise ValueError(f"{name} must contain {length} values")
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{name} values must be finite")
    return values


def expand_q(spec, n):
    packed_size = n * (n + 1) // 2
    if isinstance(spec, list):
        values = [float(value) for value in spec]
    elif spec == {"kind": "identity"}:
        values = [
            1.0 if row == col else 0.0
            for col in range(n)
            for row in range(col, n)
        ]
    else:
        raise ValueError("Q_packed must be a list or an identity descriptor")

    if len(values) != packed_size:
        raise ValueError(f"Q_packed must contain {packed_size} values")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Q_packed values must be finite")
    return values


def read_problem(filename):
    with open(filename, encoding="utf-8") as input_file:
        data = json.load(input_file)

    n = int(data["n"])
    if n <= 0:
        raise ValueError("n must be positive")

    lower = [float(value) for value in data["lower"]]
    upper = [float(value) for value in data["upper"]]
    if len(lower) != len(upper):
        raise ValueError("lower and upper must have the same length")
    m = len(lower)

    alpha = expand_vector(data["alpha"], n, "alpha")
    center = expand_vector(data["center"], n, "center")
    A = [float(value) for value in data["A"]]
    if len(A) != m * n:
        raise ValueError(f"A must contain {m * n} row-major values")

    return (
        alpha,
        A,
        lower,
        upper,
        expand_q(data["Q_packed"], n),
        float(data["volume"]),
        float(data["tracking_error"]),
        center,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("n600.json"),
        help="problem JSON file (defaults to examples/n600.json)",
    )
    args = parser.parse_args()

    alpha, A, lower, upper, Q_packed, volume, tracking_error, center = read_problem(
        args.input
    )
    solution, objective = qcp.solve_maximize(
        alpha, A, lower, upper, Q_packed, volume, tracking_error, center
    )
    print(f"n={len(solution)} objective={objective:.10g}")
    print(f"first five solution entries: {solution[:5]}")


if __name__ == "__main__":
    main()
