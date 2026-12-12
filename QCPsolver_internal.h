#ifndef QCPSOLVER_INTERNAL_H
#define QCPSOLVER_INTERNAL_H

#include <cstddef>
#include <string>
#include <vector>

enum class ConeType { Zero, Nonneg, SOC, Exp, Power3D };

struct ConeBlock {
    ConeType type;
    std::size_t offset;
    std::size_t dim;
    double alpha = 0.5;
};

struct QCPProblem {
    std::size_t n = 0;
    std::vector<std::vector<double>> P;
    std::vector<double> q;
    std::vector<std::vector<double>> A;
    std::vector<double> b;
    std::vector<ConeBlock> cones;
    double tol = 1e-8;
    int max_iter = 400;
    double sparsity = 0.0;
    std::size_t sparsity_vars = 0;
};

struct QCPResult {
    std::string status;
    int iterations = 0;
    double objective = 0.0;
    std::vector<double> x;
    std::vector<double> z;
    std::vector<double> s;
};

QCPResult solve_qcp(QCPProblem prob, const std::string& warm_path = "");

#endif
