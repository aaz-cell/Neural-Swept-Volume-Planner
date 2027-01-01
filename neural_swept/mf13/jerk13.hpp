// Included inside compare11::Window, a private MF13 build of reference11.cpp.
// Inputs in the optimizer's coordinates X=(dx,dy,R*dtheta).  On any segment
// d^3/dt^3 of the quintic is quadratic. Gauss-Legendre order 3 integrates its
// squared norm (degree 4) exactly, with a positive-semidefinite Gram matrix.
Three linear13;
double constant13 = 0.;
void prepare13(const double lambda) {
  linear13.setZero(m,3);
  if (lambda == 0.) return;
  const double half_span = 0.5 * std::sqrt(0.6);
  const double node[] = {0.5-half_span, 0.5, 0.5+half_span};
  const double weight[] = {5./18., 4./9., 5./18.};
  M A(3*n,m);
  Three B(3*n,3);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      const double u = t[i] * node[k];
      Eigen::RowVector3d h(6.,24.*u,60.*u*u);
      h *= std::sqrt(lambda * weight[k] * t[i]);
      A.row(3*i+k).noalias() = h * J.middleRows(6*i+3,3);
      B.row(3*i+k).noalias() = h * c0.middleRows(6*i+3,3);
    }
  }
  B.col(2) *= R;
  H.noalias() += A.transpose() * A;
  linear13.noalias() = A.transpose() * B;
  constant13 = .5 * B.squaredNorm();
}
