%module qcp

%{
#include "QCPsolver.h"
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
%}

%include <exception.i>
%exception {
    try {
        $action
    } catch (const std::exception& e) {
        SWIG_exception(SWIG_RuntimeError, e.what());
    }
}

%include "std_vector.i"
%include "std_pair.i"
%include "std_string.i"
%include "QCPsolver.h"

%template(DoubleVector) std::vector<double>;
%template(SolutionObjective) std::pair<std::vector<double>, double>;
%template(SolutionCostMetrics) std::pair<std::vector<double>, std::vector<double>>;

%inline %{
std::pair<std::vector<double>, double> solve_maximize(
    const std::vector<double>& alpha,
    const std::vector<double>& A,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    const std::vector<double>& Q_packed,
    double volume,
    double tracking_error,
    const std::vector<double>& center) {
    const size_t n = alpha.size();
    const size_t m = lower.size();
    if (n == 0 || center.size() != n || upper.size() != m ||
        n == std::numeric_limits<size_t>::max() ||
        n > std::numeric_limits<size_t>::max() / (n + 1) ||
        (m > 0 && n > std::numeric_limits<size_t>::max() / m) ||
        A.size() != m * n ||
        Q_packed.size() != n * (n + 1) / 2) {
        throw std::invalid_argument("Input dimensions do not match.");
    }

    std::vector<double> solution(n);
    double objective = 0.0;
    const int status = qcp_solve_maximize(
        n, m, alpha.data(), A.empty() ? nullptr : A.data(),
        lower.empty() ? nullptr : lower.data(),
        upper.empty() ? nullptr : upper.data(),
        Q_packed.data(), volume, tracking_error, center.data(),
        solution.data(), &objective);
    if (status != QCP_STATUS_OPTIMAL) {
        throw std::runtime_error(
            "qcp_solve_maximize failed with status " + std::to_string(status));
    }
    return std::make_pair(std::move(solution), objective);
}

std::pair<std::vector<double>, std::vector<double>> solve_maximize_with_costs(
    const std::vector<double>& alpha,
    const std::vector<double>& A,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    const std::vector<double>& Q_packed,
    double volume,
    double tracking_error,
    const std::vector<double>& center,
    const std::vector<double>& current_weights,
    double linear_cost_rate,
    double impact_coefficient,
    double impact_power,
    double maximum_turnover,
    const std::string& impact_model_name,
    int max_iter) {
    const size_t n = alpha.size();
    const size_t m = lower.size();
    if (n == 0 || center.size() != n || current_weights.size() != n ||
        upper.size() != m || n > std::numeric_limits<size_t>::max() / 3 ||
        n > std::numeric_limits<size_t>::max() / (n + 1) ||
        (m > 0 && n > std::numeric_limits<size_t>::max() / m) ||
        A.size() != m * n ||
        Q_packed.size() != n * (n + 1) / 2) {
        throw std::invalid_argument("Input dimensions do not match.");
    }
    QCPImpactModel impact_model;
    if (impact_model_name == "piecewise_linear") {
        impact_model = QCP_IMPACT_PIECEWISE_LINEAR;
    } else if (impact_model_name == "power_cone") {
        impact_model = QCP_IMPACT_POWER_CONE;
    } else {
        throw std::invalid_argument(
            "impact_model must be 'piecewise_linear' or 'power_cone'.");
    }
    if (max_iter <= 0)
        throw std::invalid_argument("max_iter must be positive.");

    std::vector<double> solution(n);
    double net_objective = 0.0;
    double gross_objective = 0.0;
    double transaction_cost = 0.0;
    const int status = qcp_solve_maximize_with_costs(
        n, m, alpha.data(), A.empty() ? nullptr : A.data(),
        lower.empty() ? nullptr : lower.data(),
        upper.empty() ? nullptr : upper.data(),
        Q_packed.data(), volume, tracking_error, center.data(),
        current_weights.data(), linear_cost_rate, impact_coefficient,
        impact_power, maximum_turnover, impact_model, max_iter, solution.data(),
        &net_objective, &gross_objective,
        &transaction_cost);
    if (status != QCP_STATUS_OPTIMAL) {
        throw std::runtime_error(
            "qcp_solve_maximize_with_costs failed with status " +
            std::to_string(status));
    }
    return std::make_pair(
        std::move(solution),
        std::vector<double>{net_objective, gross_objective, transaction_cost});
}
%}
