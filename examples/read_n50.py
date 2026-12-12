#!/usr/bin/env python3
"""Read a line-oriented QCP problem and solve it through the SWIG interface."""

import argparse
import math
from pathlib import Path
import sys

sys.path.append("/home/colin/libqcp")

import qcp


def checked_index(value, length, name):
    index = int(value)
    if index < 0 or index >= length:
        raise ValueError(f"{name} index {index} is out of range")
    return index


def read_problem(filename):
    records = []
    with open(filename, encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, 1):
            fields = line.split("#", 1)[0].split()
            if fields:
                records.append((line_number, fields))

    headers = {}
    for line_number, fields in records:
        if fields[0] in ("n", "m", "volume", "tracking_error"):
            if len(fields) != 2 or fields[0] in headers:
                raise ValueError(f"{filename}:{line_number}: invalid or duplicate header")
            headers[fields[0]] = fields[1]
    if not all(name in headers for name in ("n", "m", "volume", "tracking_error")):
        raise ValueError(f"{filename}: missing n, m, volume, or tracking_error")

    n = int(headers["n"])
    m = int(headers["m"])
    if n <= 0 or m < 0:
        raise ValueError(f"{filename}: n must be positive and m nonnegative")

    alpha = [0.0] * n
    center = [0.0] * n
    A = [0.0] * (m * n)
    lower = [-math.inf] * m
    upper = [math.inf] * m
    Q_packed = None

    for line_number, fields in records:
        command = fields[0]
        if command in ("n", "m", "volume", "tracking_error"):
            continue
        try:
            if command == "alpha_fill" and len(fields) == 2:
                alpha[:] = [float(fields[1])] * n
            elif command == "alpha_set" and len(fields) == 3:
                alpha[checked_index(fields[1], n, "alpha")] = float(fields[2])
            elif command == "center_fill" and len(fields) == 2:
                center[:] = [float(fields[1])] * n
            elif command == "center_set" and len(fields) == 3:
                center[checked_index(fields[1], n, "center")] = float(fields[2])
            elif command == "q_identity" and len(fields) == 1:
                Q_packed = [
                    1.0 if row == col else 0.0
                    for col in range(n)
                    for row in range(col, n)
                ]
            elif command == "a_fill" and len(fields) == 2:
                A[:] = [float(fields[1])] * (m * n)
            elif command == "a_set" and len(fields) == 4:
                row = checked_index(fields[1], m, "A row")
                col = checked_index(fields[2], n, "A column")
                A[row * n + col] = float(fields[3])
            elif command == "lower_fill" and len(fields) == 2:
                lower[:] = [float(fields[1])] * m
            elif command == "lower_set" and len(fields) == 3:
                lower[checked_index(fields[1], m, "lower")] = float(fields[2])
            elif command == "upper_fill" and len(fields) == 2:
                upper[:] = [float(fields[1])] * m
            elif command == "upper_set" and len(fields) == 3:
                upper[checked_index(fields[1], m, "upper")] = float(fields[2])
            else:
                raise ValueError("unknown command or incorrect number of values")
        except (IndexError, ValueError) as error:
            raise ValueError(f"{filename}:{line_number}: {error}") from error

    if Q_packed is None:
        raise ValueError(f"{filename}: missing q_identity command")
    return (
        alpha,
        A,
        lower,
        upper,
        Q_packed,
        float(headers["volume"]),
        float(headers["tracking_error"]),
        center,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("n50.txt"),
        help="problem text file (defaults to examples/n50.txt)",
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
