#include "QCPsolver.h"
#include "QCPsolver_internal.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

static int solve_maximize_impl(size_t n, size_t m,
                               const double *alpha,
                               const double *A,
                               const double *lower,
                               const double *upper,
                               const double *Q_packed,
                               double volume,
                               double tracking_error,
                               const double *center,
                               const double *current_weights,
                               double linear_cost_rate,
                               double impact_coefficient,
                               double impact_power,
                               double maximum_turnover,
                               QCPImpactModel impact_model,
                               int max_iter,
                               double *solution,
                               double *objective,
                               double *gross_objective,
                               double *transaction_cost) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr size_t impact_segments = 20;
    if (solution && n > 0) std::fill(solution, solution + n, nan);
    if (objective) *objective = nan;
    if (gross_objective) *gross_objective = nan;
    if (transaction_cost) *transaction_cost = nan;

    if (n == 0 || !alpha || !Q_packed || !center || !solution ||
        (m > 0 && (!A || !lower || !upper)) ||
        !std::isfinite(volume) || volume <= 0.0 ||
        !std::isfinite(tracking_error) || tracking_error <= 0.0 ||
        max_iter <= 0 ||
        m > std::numeric_limits<size_t>::max() / 2 ||
        (m > 0 && n > std::numeric_limits<size_t>::max() / m) ||
        n == std::numeric_limits<size_t>::max() ||
        n > std::numeric_limits<size_t>::max() / (n + 1) ||
        (current_weights &&
         (n > std::numeric_limits<size_t>::max() / 3 ||
          !std::isfinite(linear_cost_rate) || linear_cost_rate < 0.0 ||
          !std::isfinite(impact_coefficient) || impact_coefficient < 0.0 ||
          !std::isfinite(impact_power) || impact_power <= 1.0 ||
          !std::isfinite(maximum_turnover) || maximum_turnover < 0.0 ||
          maximum_turnover > 2.0 ||
          (impact_model != QCP_IMPACT_PIECEWISE_LINEAR &&
           impact_model != QCP_IMPACT_POWER_CONE)))) {
        return QCP_STATUS_INVALID_ARGUMENT;
    }

    try {
        const bool include_costs = current_weights != nullptr;
        const bool use_power_cone = impact_model == QCP_IMPACT_POWER_CONE;
        const size_t model_n = include_costs ? 3 * n : n;
        QCPProblem prob;
        prob.n = model_n;
        prob.max_iter = max_iter;
        prob.q.assign(model_n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(alpha[i]) || !std::isfinite(center[i]))
                return QCP_STATUS_INVALID_ARGUMENT;
            if (include_costs && !std::isfinite(current_weights[i]))
                return QCP_STATUS_INVALID_ARGUMENT;
            prob.q[i] = -alpha[i];
            if (include_costs) {
                prob.q[n + i] = linear_cost_rate;
                prob.q[2 * n + i] = impact_coefficient;
            }
        }

        const size_t packed_size = n * (n + 1) / 2;
        std::vector<double> lower_cholesky(Q_packed, Q_packed + packed_size);
        std::vector<size_t> column_offsets(n);
        size_t packed_offset = 0;
        for (size_t col = 0; col < n; ++col) {
            column_offsets[col] = packed_offset;
            packed_offset += n - col;
        }
        auto packed_at = [&](size_t row, size_t col) -> double& {
            return lower_cholesky[column_offsets[col] + row - col];
        };

        for (double value : lower_cholesky)
            if (!std::isfinite(value)) return QCP_STATUS_INVALID_ARGUMENT;

        // Factor packed Q in place. Q = L L^T, so ||L^T w||^2 = w^T Q w.
        for (size_t row = 0; row < n; ++row) {
            for (size_t col = 0; col <= row; ++col) {
                double value = packed_at(row, col);
                for (size_t k = 0; k < col; ++k)
                    value -= packed_at(row, k) * packed_at(col, k);
                if (row == col) {
                    if (!(value > 0.0) || !std::isfinite(value))
                        return QCP_STATUS_INVALID_ARGUMENT;
                    packed_at(row, col) = std::sqrt(value);
                } else {
                    packed_at(row, col) = value / packed_at(col, col);
                    if (!std::isfinite(packed_at(row, col)))
                        return QCP_STATUS_INVALID_ARGUMENT;
                }
            }
        }

        size_t linear_rows = 0;
        for (size_t row = 0; row < m; ++row) {
            if (std::isnan(lower[row]) || std::isnan(upper[row]) ||
                lower[row] == std::numeric_limits<double>::infinity() ||
                upper[row] == -std::numeric_limits<double>::infinity() ||
                lower[row] > upper[row]) {
                return QCP_STATUS_INVALID_ARGUMENT;
            }
            for (size_t col = 0; col < n; ++col)
                if (!std::isfinite(A[row * n + col]))
                    return QCP_STATUS_INVALID_ARGUMENT;
            if (!std::isfinite(lower[row]) && !std::isfinite(upper[row]))
                continue;
            if (std::isfinite(lower[row])) ++linear_rows;
            if (std::isfinite(upper[row])) ++linear_rows;
        }
        if (include_costs) {
            const size_t cost_rows_per_asset =
                use_power_cone ? 4 : impact_segments + 4;
            if (linear_rows == std::numeric_limits<size_t>::max())
                return QCP_STATUS_INVALID_ARGUMENT;
            if (n > (std::numeric_limits<size_t>::max() - linear_rows - 1) /
                        cost_rows_per_asset)
                return QCP_STATUS_INVALID_ARGUMENT;
            linear_rows += cost_rows_per_asset * n + 1;
        }

        if (linear_rows > 0) {
            prob.cones.push_back({ConeType::Nonneg, 0, linear_rows, 0.5});
            for (size_t row = 0; row < m; ++row) {
                if (!std::isfinite(lower[row]) && !std::isfinite(upper[row]))
                    continue;
                if (std::isfinite(upper[row])) {
                    std::vector<double> constraint(model_n, 0.0);
                    std::copy(A + row * n, A + (row + 1) * n, constraint.begin());
                    prob.A.push_back(std::move(constraint));
                    prob.b.push_back(upper[row]);
                }
                if (std::isfinite(lower[row])) {
                    std::vector<double> negated_row(model_n, 0.0);
                    for (size_t col = 0; col < n; ++col)
                        negated_row[col] = -A[row * n + col];
                    prob.A.push_back(std::move(negated_row));
                    prob.b.push_back(-lower[row]);
                }
            }
            if (include_costs) {
                std::vector<double> turnover_limit_row(model_n, 0.0);
                for (size_t i = 0; i < n; ++i)
                    turnover_limit_row[n + i] = 1.0;
                prob.A.push_back(std::move(turnover_limit_row));
                prob.b.push_back(maximum_turnover);

                for (size_t i = 0; i < n; ++i) {
                    std::vector<double> buy_constraint(model_n, 0.0);
                    buy_constraint[i] = 1.0;
                    buy_constraint[n + i] = -1.0;
                    prob.A.push_back(std::move(buy_constraint));
                    prob.b.push_back(current_weights[i]);

                    std::vector<double> sell_constraint(model_n, 0.0);
                    sell_constraint[i] = -1.0;
                    sell_constraint[n + i] = -1.0;
                    prob.A.push_back(std::move(sell_constraint));
                    prob.b.push_back(-current_weights[i]);

                    std::vector<double> nonnegative_turnover(model_n, 0.0);
                    nonnegative_turnover[n + i] = -1.0;
                    prob.A.push_back(std::move(nonnegative_turnover));
                    prob.b.push_back(0.0);

                    std::vector<double> bounded_turnover(model_n, 0.0);
                    bounded_turnover[n + i] = 1.0;
                    prob.A.push_back(std::move(bounded_turnover));
                    prob.b.push_back(1.0);

                    for (size_t segment = 0;
                         !use_power_cone && segment < impact_segments; ++segment) {
                        const double x0 = static_cast<double>(segment) / impact_segments;
                        const double x1 = static_cast<double>(segment + 1) / impact_segments;
                        const double y0 = std::pow(x0, impact_power);
                        const double y1 = std::pow(x1, impact_power);
                        const double slope = (y1 - y0) / (x1 - x0);
                        const double intercept = y0 - slope * x0;

                        std::vector<double> impact_epigraph(model_n, 0.0);
                        impact_epigraph[n + i] = slope;
                        impact_epigraph[2 * n + i] = -1.0;
                        prob.A.push_back(std::move(impact_epigraph));
                        prob.b.push_back(-intercept);
                    }
                }
            }
        }

        const double radii[] = {std::sqrt(volume), std::sqrt(tracking_error)};
        const size_t soc_dim = n + 1;
        for (size_t which = 0; which < 2; ++which) {
            const size_t offset = prob.b.size();
            prob.cones.push_back({ConeType::SOC, offset, soc_dim, 0.5});
            std::vector<double> radius_row(model_n, 0.0);
            prob.A.push_back(std::move(radius_row));
            prob.b.push_back(radii[which]);
            for (size_t k = 0; k < n; ++k) {
                std::vector<double> row(model_n, 0.0);
                double center_component = 0.0;
                for (size_t col = k; col < n; ++col) {
                    const double coefficient = packed_at(col, k);
                    row[col] = -coefficient;
                    center_component += coefficient * center[col];
                }
                if (!std::isfinite(center_component))
                    return QCP_STATUS_INVALID_ARGUMENT;
                prob.A.push_back(std::move(row));
                prob.b.push_back(which == 0 ? 0.0 : -center_component);
            }
        }

        if (include_costs && use_power_cone) {
            const double cone_alpha = 1.0 / impact_power;
            for (size_t i = 0; i < n; ++i) {
                const size_t offset = prob.b.size();
                prob.cones.push_back({ConeType::Power3D, offset, 3, cone_alpha});

                std::vector<double> impact_cost_row(model_n, 0.0);
                impact_cost_row[2 * n + i] = -1.0;
                prob.A.push_back(std::move(impact_cost_row));
                prob.b.push_back(0.0);

                prob.A.emplace_back(model_n, 0.0);
                prob.b.push_back(1.0);

                std::vector<double> turnover_row(model_n, 0.0);
                turnover_row[n + i] = -1.0;
                prob.A.push_back(std::move(turnover_row));
                prob.b.push_back(0.0);
            }
        }

        QCPResult res = solve_qcp(std::move(prob));
        if (res.status != "Optimal" && res.status != "AlmostSolved") {
            return res.status == "Infeasible" ? QCP_STATUS_INFEASIBLE : QCP_STATUS_SOLVER_FAILURE;
        }
        double result_objective = 0.0;
        double result_gross_objective = 0.0;
        double result_transaction_cost = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(res.x[i]))
                return QCP_STATUS_SOLVER_FAILURE;
            result_gross_objective += alpha[i] * res.x[i];
            if (include_costs) {
                const double turnover = std::abs(res.x[i] - current_weights[i]);
                result_transaction_cost += linear_cost_rate * turnover +
                    impact_coefficient * std::pow(turnover, impact_power);
            }
        }
        result_objective = result_gross_objective - result_transaction_cost;
        if (!std::isfinite(result_objective))
            return QCP_STATUS_SOLVER_FAILURE;
        std::copy_n(res.x.begin(), n, solution);
        if (objective) *objective = result_objective;
        if (gross_objective) *gross_objective = result_gross_objective;
        if (transaction_cost) *transaction_cost = result_transaction_cost;
        return QCP_STATUS_OPTIMAL;
    } catch (const std::exception&) {
        return QCP_STATUS_SOLVER_FAILURE;
    }
}

extern "C" int qcp_solve_maximize(size_t n, size_t m,
                                  const double *alpha,
                                  const double *A,
                                  const double *lower,
                                  const double *upper,
                                  const double *Q_packed,
                                  double volume,
                                  double tracking_error,
                                  const double *center,
                                  double *solution,
                                  double *objective) {
    return solve_maximize_impl(n, m, alpha, A, lower, upper, Q_packed,
                               volume, tracking_error, center, nullptr,
                               0.0, 0.0, 2.0, 0.0,
                               QCP_IMPACT_PIECEWISE_LINEAR, 400,
                               solution, objective,
                               nullptr, nullptr);
}

extern "C" int qcp_solve_maximize_with_costs(size_t n, size_t m,
                                             const double *alpha,
                                             const double *A,
                                             const double *lower,
                                             const double *upper,
                                             const double *Q_packed,
                                             double volume,
                                             double tracking_error,
                                             const double *center,
                                             const double *current_weights,
                                             double linear_cost_rate,
                                             double impact_coefficient,
                                             double impact_power,
                                             double maximum_turnover,
                                             QCPImpactModel impact_model,
                                             int max_iter,
                                             double *solution,
                                             double *net_objective,
                                             double *gross_objective,
                                             double *transaction_cost) {
    return solve_maximize_impl(n, m, alpha, A, lower, upper, Q_packed,
                               volume, tracking_error, center, current_weights,
                               linear_cost_rate, impact_coefficient, impact_power,
                               maximum_turnover, impact_model, max_iter,
                               solution, net_objective, gross_objective,
                               transaction_cost);
}
