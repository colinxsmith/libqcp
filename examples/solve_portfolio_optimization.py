#!/usr/bin/env python3
"""Solve the Black-Litterman portfolio input in portfolio_optimization.json."""

import json
import math
from pathlib import Path

import qcp


def main():
    filename = Path(__file__).resolve().parents[1] / "portfolio_optimization.json"
    with filename.open(encoding="utf-8") as input_file:
        problem = json.load(input_file)

    upper = [
        math.inf if value is None else float(value)
        for value in problem["upper"]
    ]
    solution, metrics = qcp.solve_maximize_with_costs(
        problem["alpha"],
        problem["A"],
        problem["lower"],
        upper,
        problem["Q_packed"],
        problem["volume"],
        problem["tracking_error"],
        problem["center"],
        problem["current_weights"],
        problem["linear_cost_rate"],
        problem["market_impact_coefficient"],
        problem["market_impact_power"],
        problem["maximum_one_way_turnover"],
    )
    net_return, gross_return, total_cost = metrics
    linear_cost = problem["linear_cost_rate"] * sum(
        abs(weight - current)
        for weight, current in zip(solution, problem["current_weights"])
    )
    impact_cost = problem["market_impact_coefficient"] * sum(
        abs(weight - current) ** problem["market_impact_power"]
        for weight, current in zip(solution, problem["current_weights"])
    )
    one_way_turnover = sum(
        abs(weight - current)
        for weight, current in zip(solution, problem["current_weights"])
    )

    print(f"Gross expected annual return: {gross_return:.6%}")
    print(f"Transaction costs: {total_cost:.6%} "
          f"(linear {linear_cost:.6%}, impact {impact_cost:.6%})")
    print(f"Net expected annual return: {net_return:.6%}")
    print(f"Absolute risk limit: {math.sqrt(problem['volume']):.2%}")
    print(f"Relative risk limit: {math.sqrt(problem['tracking_error']):.2%}")
    print(f"One-way turnover: {one_way_turnover:.2%} "
          f"(limit {problem['maximum_one_way_turnover']:.2%})")
    for asset, weight in zip(problem["assets"], solution):
        print(f"{asset},{weight:.10f}")


if __name__ == "__main__":
    main()
