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

#ifdef __cplusplus
}
#endif

#endif
