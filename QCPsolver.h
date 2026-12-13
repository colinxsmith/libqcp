#ifndef QCPSOLVER_H
#define QCPSOLVER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum QCPStatus {
    QCP_STATUS_OPTIMAL = 0,
    QCP_STATUS_INVALID_ARGUMENT = 1,
    QCP_STATUS_INFEASIBLE = 2,
    QCP_STATUS_SOLVER_FAILURE = 3
};

enum QCPImpactModel {
    QCP_IMPACT_PIECEWISE_LINEAR = 0,
    QCP_IMPACT_POWER_CONE = 1
};

/*
 * Maximize alpha^T w subject to
 *   lower <= A w <= upper,
 *   w^T Q w <= volume,
 *   (w - center)^T Q (w - center) <= tracking_error.
 *
 * A is row-major with m rows and n columns. Q is packed lower-triangular
 * by columns: [q11, q21, q22, q31, q32, q33, ...].
 * lower and upper may contain -/+ infinity to omit the corresponding bound.
 * volume and tracking_error must be finite and strictly positive.
 * On success, solution has n entries and objective (if non-NULL) is alpha^T w.
 * Returns a QCP_STATUS_* value. The strict input inequalities are solved using
 * their closed convex relaxation, as required by conic optimization.
 */
int qcp_solve_maximize(size_t n, size_t m,
                       const double *alpha,
                       const double *A,
                       const double *lower,
                       const double *upper,
                       const double *Q_packed,
                       double volume,
                       double tracking_error,
                       const double *center,
                       double *solution,
                       double *objective);

/*
 * Maximize net return after proportional and power market-impact costs:
 *   alpha^T w - sum_i [linear_cost_rate * |w_i-current_weights_i|
 *                      + impact_coefficient * |w_i-current_weights_i|^impact_power].
 * impact_power must be greater than 1. Costs and alpha use the same return horizon.
 * The power cost is modeled by a conservative 20-segment piecewise-linear
 * approximation over per-asset turnover in [0, 1] by default, or exactly with
 * the 3D power cone when QCP_IMPACT_POWER_CONE is selected.
 * maximum_turnover limits sum_i |w_i-current_weights_i| in [0, 2].
 * max_iter is the solver iteration limit and must be positive.
 * net_objective, gross_objective, and transaction_cost may be NULL.
 */
int qcp_solve_maximize_with_costs(size_t n, size_t m,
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
                                  enum QCPImpactModel impact_model,
                                  int max_iter,
                                  double *solution,
                                  double *net_objective,
                                  double *gross_objective,
                                  double *transaction_cost);

#ifdef __cplusplus
}
#endif

#endif
