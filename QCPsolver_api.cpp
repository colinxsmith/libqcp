#include "QCPsolver.h"
#include "QCPsolver_internal.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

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
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (solution && n > 0) std::fill(solution, solution + n, nan);
    if (objective) *objective = nan;

    if (n == 0 || !alpha || !Q_packed || !center || !solution ||
        (m > 0 && (!A || !lower || !upper)) ||
        !std::isfinite(volume) || volume <= 0.0 ||
        !std::isfinite(tracking_error) || tracking_error <= 0.0 ||
        m > std::numeric_limits<size_t>::max() / 2 ||
        (m > 0 && n > std::numeric_limits<size_t>::max() / m) ||
        n == std::numeric_limits<size_t>::max() ||
        n > std::numeric_limits<size_t>::max() / (n + 1)) {
        return QCP_STATUS_INVALID_ARGUMENT;
    }

    try {
        QCPProblem prob;
        prob.n = n;
        prob.q.resize(n);
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(alpha[i]) || !std::isfinite(center[i]))
                return QCP_STATUS_INVALID_ARGUMENT;
            prob.q[i] = -alpha[i];
        }

        std::vector<std::vector<double>> q_matrix(n, std::vector<double>(n, 0.0));
        size_t packed_index = 0;
        for (size_t col = 0; col < n; ++col) {
            for (size_t row = col; row < n; ++row) {
                const double value = Q_packed[packed_index++];
                if (!std::isfinite(value)) return QCP_STATUS_INVALID_ARGUMENT;
                q_matrix[row][col] = value;
                q_matrix[col][row] = value;
            }
        }

        // Q = L L^T, so ||L^T w||^2 = w^T Q w.
        std::vector<std::vector<double>> lower_cholesky(n, std::vector<double>(n, 0.0));
        for (size_t row = 0; row < n; ++row) {
            for (size_t col = 0; col <= row; ++col) {
                double value = q_matrix[row][col];
                for (size_t k = 0; k < col; ++k)
                    value -= lower_cholesky[row][k] * lower_cholesky[col][k];
                if (row == col) {
                    if (!(value > 0.0) || !std::isfinite(value))
                        return QCP_STATUS_INVALID_ARGUMENT;
                    lower_cholesky[row][col] = std::sqrt(value);
                } else {
                    lower_cholesky[row][col] = value / lower_cholesky[col][col];
                    if (!std::isfinite(lower_cholesky[row][col]))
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

        if (linear_rows > 0) {
            prob.cones.push_back({ConeType::Nonneg, 0, linear_rows, 0.5});
            for (size_t row = 0; row < m; ++row) {
                if (!std::isfinite(lower[row]) && !std::isfinite(upper[row]))
                    continue;
                if (std::isfinite(upper[row])) {
                    prob.A.emplace_back(A + row * n, A + (row + 1) * n);
                    prob.b.push_back(upper[row]);
                }
                if (std::isfinite(lower[row])) {
                    std::vector<double> negated_row(n);
                    for (size_t col = 0; col < n; ++col)
                        negated_row[col] = -A[row * n + col];
                    prob.A.push_back(std::move(negated_row));
                    prob.b.push_back(-lower[row]);
                }
            }
        }

        const double radii[] = {std::sqrt(volume), std::sqrt(tracking_error)};
        const size_t soc_dim = n + 1;
        for (size_t which = 0; which < 2; ++which) {
            const size_t offset = prob.b.size();
            prob.cones.push_back({ConeType::SOC, offset, soc_dim, 0.5});
            std::vector<double> radius_row(n, 0.0);
            prob.A.push_back(std::move(radius_row));
            prob.b.push_back(radii[which]);
            for (size_t k = 0; k < n; ++k) {
                std::vector<double> row(n, 0.0);
                double center_component = 0.0;
                for (size_t col = k; col < n; ++col) {
                    const double coefficient = lower_cholesky[col][k];
                    row[col] = -coefficient;
                    center_component += coefficient * center[col];
                }
                if (!std::isfinite(center_component))
                    return QCP_STATUS_INVALID_ARGUMENT;
                prob.A.push_back(std::move(row));
                prob.b.push_back(which == 0 ? 0.0 : -center_component);
            }
        }

        QCPResult res = solve_qcp(std::move(prob));
        if (res.status != "Optimal" && res.status != "AlmostSolved") {
            return res.status == "Infeasible" ? QCP_STATUS_INFEASIBLE : QCP_STATUS_SOLVER_FAILURE;
        }
        double result_objective = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(res.x[i]))
                return QCP_STATUS_SOLVER_FAILURE;
            result_objective += alpha[i] * res.x[i];
        }
        if (!std::isfinite(result_objective))
            return QCP_STATUS_SOLVER_FAILURE;
        std::copy(res.x.begin(), res.x.end(), solution);
        if (objective) *objective = result_objective;
        return QCP_STATUS_OPTIMAL;
    } catch (const std::exception&) {
        return QCP_STATUS_SOLVER_FAILURE;
    }
}
