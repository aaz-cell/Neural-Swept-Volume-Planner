#pragma once
// Replace only the time->state interface for the common-trajectory benchmark.
// Keep all of sv_manager's searches, gradient descent, GSIP expansion and tolerances.
#include <algorithm>
#include <Eigen/Dense>
#include <vector>

class Bspline final {
    const double* coeffs;
    std::vector<double> knots;
    Eigen::Vector3d eval(double t, int derivative) const {
        const auto it = std::upper_bound(knots.begin()+1, knots.end()-1, t);
        const int j = int(it - knots.begin()) - 1;
        const double s = std::clamp(t, knots.front(), knots.back()) - knots[j];
        const double* p = coeffs + j * 18;
        Eigen::Vector3d y = Eigen::Vector3d::Zero();
        for (int k=5; k>=derivative; --k)
            y = y*s + Eigen::Map<const Eigen::Vector3d>(p+3*k)*(derivative ? k : 1);
        return y;
    }
public:
    Bspline(int n, const double* c, const double* dt): coeffs(c), knots(n+1) {
        for (int i=0; i<n; ++i) knots[i+1] = knots[i] + dt[i];
    }
    double getTotalDuration() const { return knots.back(); }
    Eigen::Vector3d getPos(double t) const { return eval(t,0); }
    Eigen::Vector3d getVel(double t) const { return eval(t,1); }
    void getPosAndVel(double t, Eigen::Vector3d& x, Eigen::Vector3d& v) const {
        x=getPos(t); v=getVel(t);
    }
};
