// arnoldi_cnonsym — largest-magnitude eigenvalues of a complex non-Hermitian
// operator via arnoldi::Arnoldi<Kind::Nonsym, std::complex<double>>
// (the znaupd / zneupd path).
//
//   A = tridiag(sub, diag_k, sup) with complex entries; non-normal.
//
// Eigenvalues are genuinely complex (no conjugate-pair structure), so the
// result is one complex array of size nev plus an n x nev complex eigenvector
// matrix.

#include <arnoldi/arnoldi.hpp>

#include <complex>
#include <cstdio>

int main() {
    using cplx = std::complex<double>;
    const int n = 128, nev = 4, ncv = 20;

    const cplx sub(-1.0, 0.3), sup(-1.0, -0.2);
    auto       diag = [](int k) { return cplx(2.0 + 0.05 * k, 0.1 * k); };

    arnoldi::Arnoldi<arnoldi::Kind::Nonsym, cplx> solver("I", n, "LM", nev, ncv);
    solver.tol(0.0).maxiter(500);

    solver.solve([&](const cplx* x, cplx* y) {
        y[0] = diag(0) * x[0] + sup * x[1];
        for (int i = 1; i < n - 1; ++i) y[i] = sub * x[i - 1] + diag(i) * x[i] + sup * x[i + 1];
        y[n - 1] = sub * x[n - 2] + diag(n - 1) * x[n - 1];
    });

    if (!solver.converged()) {
        std::printf("cnaupd failed, info = %d\n", solver.info());
        return 1;
    }

    auto r = solver.eigenpairs();  // ComplexNonsymResult: values (nev), vectors (n x nev)
    std::printf("Largest %d eigenvalues (complex non-Hermitian, n=%d):\n", nev, n);
    for (int i = 0; i < nev; ++i)
        std::printf("  lambda[%d] = %.12g %+.12g i\n", i, r.values[i].real(), r.values[i].imag());
    std::printf("iterations=%d, OP applies=%d\n", solver.num_iterations(), solver.num_op_applies());
    return 0;
}
