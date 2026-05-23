// Unit tests for the complex non-Hermitian path (Phase 1):
//   - cneigh : eigenvalues + Ritz estimates of a complex upper-Hessenberg H
//   - cnaitr : complex Arnoldi factorization  A V = V H + r e_k^H
//
// Both are templated on the complex scalar type, so every test runs for
// std::complex<double> and std::complex<float>.

#include <arnoldi/comm.hpp>
#include <arnoldi/detail/cnonsym.hpp>
#include <arnoldi/detail/eig.hpp>
#include <arnoldi/detail/helpers.hpp>
#include <arnoldi/detail/ops.hpp>
#include <arnoldi/detail/sort.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

using arnoldi::detail::Ops;

namespace {

  template <typename Real>
  Real tol_for() {
    return std::is_same_v<Real, double> ? Real(1e-9) : Real(2e-3);
  }

  // ---- cneigh: build a complex upper-Hessenberg H with distinct eigenvalues,
  //      then verify each returned (ritz, eigenvector) is a genuine eigenpair
  //      and that the Ritz estimates are consistent with rnorm * |y(n)|.
  template <typename Cplx>
  void run_cneigh() {
    using Real = typename Cplx::value_type;
    const int  n   = 5;
    const int  ldh = n, ldq = n;
    const Real rnorm = Real(0.75);

    std::vector<Cplx> h(static_cast<std::size_t>(ldh) * n, Cplx(0));
    // Upper-Hessenberg: distinct complex diagonal, complex super-diagonals,
    // small real sub-diagonal (as produced by a complex Arnoldi run).
    for (int j = 0; j < n; ++j) {
      h[j + j * ldh] = Cplx(Real(j + 1), Real(-0.3) * Real(j + 1));  // distinct diag
      for (int i = 0; i < j; ++i) h[i + j * ldh] = Cplx(Real(0.2) / Real(j - i + 1), Real(0.1));
      if (j + 1 < n) h[(j + 1) + j * ldh] = Cplx(Real(0.4), Real(0));  // subdiagonal
    }

    std::vector<Cplx> ritz(n), q(static_cast<std::size_t>(ldq) * n), bounds(n);
    std::vector<Cplx> workl(static_cast<std::size_t>(n) * n + 2 * n);
    std::vector<Real> rwork(n);
    int               ierr = 0;

    arnoldi::detail::cneigh<Cplx>(rnorm, n, h.data(), ldh, ritz.data(), bounds.data(), q.data(), ldq, workl.data(),
                                  rwork.data(), ierr);
    REQUIRE(ierr == 0);

    const Real tol = tol_for<Real>();

    // (a) trace(H) == sum of eigenvalues.
    Cplx trace(0), sum(0);
    for (int i = 0; i < n; ++i) {
      trace += h[i + i * ldh];
      sum += ritz[i];
    }
    CHECK(std::abs(trace - sum) < tol);

    // (b) each (ritz[j], q[:,j]) satisfies H q = ritz q, and bounds match.
    for (int j = 0; j < n; ++j) {
      Real resnorm = Real(0), qnorm = Real(0);
      for (int i = 0; i < n; ++i) {
        Cplx hq(0);
        for (int m = 0; m < n; ++m) hq += h[i + m * ldh] * q[m + j * ldq];
        Cplx r = hq - ritz[j] * q[i + j * ldq];
        resnorm += std::norm(r);
        qnorm += std::norm(q[i + j * ldq]);
      }
      resnorm = std::sqrt(resnorm);
      qnorm   = std::sqrt(qnorm);
      INFO("eigenpair " << j << " residual " << resnorm);
      CHECK(resnorm < tol);
      CHECK(std::abs(qnorm - Real(1)) < tol);  // unit 2-norm

      // Ritz estimate == rnorm * |last component of the eigenvector| (stored
      // as a complex with zero imaginary part).
      Real expect = rnorm * std::abs(q[(n - 1) + j * ldq]);
      CHECK(std::abs(std::real(bounds[j]) - expect) < tol);
      CHECK(std::real(bounds[j]) >= Real(0));
      CHECK(std::abs(std::imag(bounds[j])) < tol);
    }
  }

  // ---- cnaitr: build a k-step Arnoldi factorization of a dense complex,
  //      non-Hermitian A and verify  A V = V H + r e_k^H  with V^H V = I.
  template <typename Cplx>
  void run_cnaitr() {
    using Real = typename Cplx::value_type;
    const int n = 8, k = 5;  // build k Arnoldi vectors from scratch
    const int ldv = n, ldh = k;

    // Dense, diagonally-dominant non-Hermitian A (column-major).
    std::vector<Cplx> A(static_cast<std::size_t>(n) * n, Cplx(0));
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        if (i == j)
          A[i + j * n] = Cplx(Real(i + 2), Real(0.5));
        else
          A[i + j * n] = Cplx(Real(0.1) / Real(std::abs(i - j) + 1), Real(-0.2) / Real(std::abs(i - j) + 1));
      }
    auto matvec = [&](const Cplx* x, Cplx* y) {
      for (int i = 0; i < n; ++i) {
        Cplx s(0);
        for (int j = 0; j < n; ++j) s += A[i + j * n] * x[j];
        y[i] = s;
      }
    };

    std::vector<Cplx> v(static_cast<std::size_t>(ldv) * k, Cplx(0));
    std::vector<Cplx> h(static_cast<std::size_t>(ldh) * k, Cplx(0));
    std::vector<Cplx> resid(n), workd(3 * n), workc(k);
    arnoldi::SerialComm comm;

    // Seed the starting residual; cnaitr normalises resid -> v_1.
    for (int i = 0; i < n; ++i) resid[i] = Cplx(Real(1) + Real(0.1) * i, Real(0.2) * i - Real(0.3));
    Real rnorm = Ops<Cplx>::nrm2(n, resid.data(), 1);

    int info = 0;
    arnoldi::detail::cnaitr<Cplx>("I", n, 0, k, /*nb=*/1, resid.data(), rnorm, v.data(), ldv, h.data(), ldh, workd.data(),
                                  workc.data(), info, matvec, [](const Cplx*, Cplx*) {}, comm);
    REQUIRE(info == 0);

    const Real tol = tol_for<Real>();

    // (a) V^H V == I.
    for (int a = 0; a < k; ++a)
      for (int b = 0; b < k; ++b) {
        Cplx d(0);
        for (int i = 0; i < n; ++i) d += std::conj(v[i + a * ldv]) * v[i + b * ldv];
        Cplx expect = (a == b) ? Cplx(1) : Cplx(0);
        CHECK(std::abs(d - expect) < tol);
      }

    // (b) rnorm == ||resid||.
    CHECK(std::abs(rnorm - Ops<Cplx>::nrm2(n, resid.data(), 1)) < tol);

    // (c) resid orthogonal to the basis V (B = I).
    for (int a = 0; a < k; ++a) {
      Cplx d(0);
      for (int i = 0; i < n; ++i) d += std::conj(v[i + a * ldv]) * resid[i];
      CHECK(std::abs(d) < tol);
    }

    // (d) Arnoldi relation, column by column:
    //     A v_j = sum_i h(i,j) v_i           for j < k-1
    //     A v_{k-1} = sum_i h(i,k-1) v_i + r  for the last column.
    std::vector<Cplx> Av(n), Vh(n);
    for (int j = 0; j < k; ++j) {
      matvec(&v[j * ldv], Av.data());
      // Vh = V * h(:,j)
      for (int i = 0; i < n; ++i) Vh[i] = Cplx(0);
      for (int m = 0; m < k; ++m)
        for (int i = 0; i < n; ++i) Vh[i] += v[i + m * ldv] * h[m + j * ldh];

      Real diff = Real(0);
      for (int i = 0; i < n; ++i) {
        Cplx d = Av[i] - Vh[i];
        if (j == k - 1) d -= resid[i];  // last column carries the residual
        diff += std::norm(d);
      }
      diff = std::sqrt(diff);
      INFO("Arnoldi relation column " << j << " residual " << diff);
      CHECK(diff < tol);
    }
  }

  // ---- csortc: shellsort of a complex array, permutation applied to y.
  template <typename Cplx>
  void run_csortc() {
    using Real = typename Cplx::value_type;
    // magnitudes 3,1,2 ; LM sorts ascending so wanted (largest) end up last.
    std::vector<Cplx> x = {Cplx(3, 0), Cplx(1, 0), Cplx(2, 0)};
    std::vector<Cplx> y = {Cplx(10, 0), Cplx(20, 0), Cplx(30, 0)};
    arnoldi::detail::csortc<Cplx>("LM", true, 3, x.data(), y.data());
    CHECK(std::abs(x[0] - Cplx(1, 0)) < Real(1e-6));
    CHECK(std::abs(x[1] - Cplx(2, 0)) < Real(1e-6));
    CHECK(std::abs(x[2] - Cplx(3, 0)) < Real(1e-6));
    CHECK(std::abs(y[0] - Cplx(20, 0)) < Real(1e-6));  // permutation followed
    CHECK(std::abs(y[1] - Cplx(30, 0)) < Real(1e-6));
    CHECK(std::abs(y[2] - Cplx(10, 0)) < Real(1e-6));

    // LR sorts by real part ascending.
    std::vector<Cplx> w = {Cplx(2, 9), Cplx(-1, 0), Cplx(5, 1)};
    arnoldi::detail::csortc<Cplx>("LR", false, 3, w.data(), w.data());
    CHECK(std::real(w[0]) < std::real(w[1]));
    CHECK(std::real(w[1]) < std::real(w[2]));
  }

  // ---- cngets: after selection the kev "wanted" Ritz values sit at the
  //      high end [np, np+kev). For which="LM" that means the largest mags.
  template <typename Cplx>
  void run_cngets() {
    using Real      = typename Cplx::value_type;
    const int kev = 2, np = 3, n = kev + np;
    std::vector<Cplx> ritz   = {Cplx(1, 0), Cplx(4, 0), Cplx(2, 0), Cplx(5, 0), Cplx(3, 0)};
    std::vector<Cplx> bounds = {Cplx(0.1, 0), Cplx(0.2, 0), Cplx(0.3, 0), Cplx(0.4, 0), Cplx(0.5, 0)};
    arnoldi::detail::cngets<Cplx>(/*ishift=*/0, "LM", kev, np, ritz.data(), bounds.data());
    // ascending magnitude overall
    for (int i = 0; i + 1 < n; ++i) CHECK(std::abs(ritz[i]) <= std::abs(ritz[i + 1]) + Real(1e-6));
    // the two largest (4 and 5) are the wanted ones at the top
    CHECK(std::abs(ritz[np]) > Real(3.5));
    CHECK(std::abs(ritz[np + 1]) > Real(3.5));
  }

  // ---- cnapps: build a (kev+np)-step factorization, apply the np unwanted
  //      Ritz values as shifts, and verify the compressed kev-step relation
  //          A V_kev = V_kev H_kev + r e_kev^H,  V_kev^H V_kev = I,  r _|_ V_kev
  //      plus that H_kev's spectrum equals the kev wanted Ritz values
  //      (the defining property of exact-shift restart).
  template <typename Cplx>
  void run_cnapps() {
    using Real = typename Cplx::value_type;
    const int n = 12, nev = 3, ncv = 8;
    const int kev = nev, np = ncv - nev, kplusp = ncv;  // 3 + 5 = 8
    const int ldv = n, ldh = kplusp, ldq = kplusp;
    const Real rtol = std::is_same_v<Real, double> ? Real(1e-9) : Real(2e-3);
    const Real etol = std::is_same_v<Real, double> ? Real(1e-6) : Real(5e-2);

    std::vector<Cplx> A(static_cast<std::size_t>(n) * n, Cplx(0));
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        A[i + j * n] = (i == j) ? Cplx(Real(i + 2), Real(0.4))
                                : Cplx(Real(0.12) / Real(std::abs(i - j) + 1), Real(-0.18) / Real(std::abs(i - j) + 1));
    auto matvec = [&](const Cplx* x, Cplx* y) {
      for (int i = 0; i < n; ++i) {
        Cplx s(0);
        for (int j = 0; j < n; ++j) s += A[i + j * n] * x[j];
        y[i] = s;
      }
    };

    std::vector<Cplx>   v(static_cast<std::size_t>(ldv) * kplusp, Cplx(0));
    std::vector<Cplx>   h(static_cast<std::size_t>(ldh) * kplusp, Cplx(0));
    std::vector<Cplx>   resid(n), workd(3 * n), workc(kplusp);
    arnoldi::SerialComm comm;

    for (int i = 0; i < n; ++i) resid[i] = Cplx(Real(1) - Real(0.05) * i, Real(0.15) * i - Real(0.2));
    Real rnorm = Ops<Cplx>::nrm2(n, resid.data(), 1);

    int info = 0;
    arnoldi::detail::cnaitr<Cplx>("I", n, 0, kplusp, 1, resid.data(), rnorm, v.data(), ldv, h.data(), ldh, workd.data(),
                                  workc.data(), info, matvec, [](const Cplx*, Cplx*) {}, comm);
    REQUIRE(info == 0);

    // Ritz values of the full H, then exact-shift selection.
    std::vector<Cplx> ritz(kplusp), qeig(static_cast<std::size_t>(kplusp) * kplusp), bounds(kplusp);
    std::vector<Cplx> workl(static_cast<std::size_t>(kplusp) * kplusp + 2 * kplusp);
    std::vector<Real> rwork(kplusp);
    int               ierr = 0;
    arnoldi::detail::cneigh<Cplx>(rnorm, kplusp, h.data(), ldh, ritz.data(), bounds.data(), qeig.data(), kplusp, workl.data(),
                                  rwork.data(), ierr);
    REQUIRE(ierr == 0);

    arnoldi::detail::cngets<Cplx>(/*ishift=*/1, "LM", kev, np, ritz.data(), bounds.data());

    // Wanted Ritz values (kept set) are ritz[np .. np+kev).
    std::vector<Cplx> wanted(ritz.begin() + np, ritz.begin() + np + kev);

    // Apply the np shifts (ritz[0..np-1]) -> compress to kev steps.
    std::vector<Cplx> qapps(static_cast<std::size_t>(kplusp) * kplusp);
    arnoldi::detail::cnapps<Cplx>(n, kev, np, ritz.data(), v.data(), ldv, h.data(), ldh, resid.data(), qapps.data(), ldq,
                                  rwork.data(), workd.data());

    // (a) V_kev^H V_kev = I.
    for (int a = 0; a < kev; ++a)
      for (int b = 0; b < kev; ++b) {
        Cplx d(0);
        for (int i = 0; i < n; ++i) d += std::conj(v[i + a * ldv]) * v[i + b * ldv];
        CHECK(std::abs(d - ((a == b) ? Cplx(1) : Cplx(0))) < rtol);
      }

    // (b) resid _|_ V_kev.
    for (int a = 0; a < kev; ++a) {
      Cplx d(0);
      for (int i = 0; i < n; ++i) d += std::conj(v[i + a * ldv]) * resid[i];
      CHECK(std::abs(d) < rtol);
    }

    // (c) compressed Arnoldi relation A V_kev = V_kev H_kev + r e_kev^H.
    std::vector<Cplx> Av(n), Vh(n);
    for (int j = 0; j < kev; ++j) {
      matvec(&v[j * ldv], Av.data());
      for (int i = 0; i < n; ++i) Vh[i] = Cplx(0);
      for (int m = 0; m < kev; ++m)
        for (int i = 0; i < n; ++i) Vh[i] += v[i + m * ldv] * h[m + j * ldh];
      Real diff = Real(0);
      for (int i = 0; i < n; ++i) {
        Cplx d = Av[i] - Vh[i];
        if (j == kev - 1) d -= resid[i];
        diff += std::norm(d);
      }
      INFO("compressed Arnoldi column " << j << " residual " << std::sqrt(diff));
      CHECK(std::sqrt(diff) < rtol);
    }

    // (d) spectrum of H_kev == wanted Ritz set (exact-shift property).
    std::vector<Cplx> ritzk(kev), qk(static_cast<std::size_t>(kev) * kev), worklk(static_cast<std::size_t>(kev) * kev + 2 * kev),
        bk(kev);
    std::vector<Real> rwk(kev);
    int               ierrk = 0;
    arnoldi::detail::cneigh<Cplx>(Real(1), kev, h.data(), ldh, ritzk.data(), bk.data(), qk.data(), kev, worklk.data(),
                                  rwk.data(), ierrk);
    REQUIRE(ierrk == 0);
    auto bymag = [](const Cplx& a, const Cplx& b) { return std::abs(a) < std::abs(b); };
    std::sort(ritzk.begin(), ritzk.end(), bymag);
    std::sort(wanted.begin(), wanted.end(), bymag);
    for (int i = 0; i < kev; ++i) {
      INFO("H_kev eigenvalue " << i << " vs wanted Ritz");
      CHECK(std::abs(ritzk[i] - wanted[i]) < etol);
    }
  }

  // ---- cnaupd: full IRA eigensolve of an upper-bidiagonal (non-normal,
  //      non-Hermitian) complex operator whose spectrum is exactly its
  //      diagonal. Verifies the whole pipeline converges to the nev
  //      largest-magnitude eigenvalues.
  template <typename Cplx>
  void run_cnaupd() {
    using Real = typename Cplx::value_type;
    const int  n = 30, nev = 4, ncv = 12;
    const Real tol0 = std::is_same_v<Real, double> ? Real(1e-10) : Real(1e-6);
    const Real etol = std::is_same_v<Real, double> ? Real(1e-7) : Real(1e-2);

    std::vector<Cplx> diag(n);
    for (int k = 0; k < n; ++k) diag[k] = Cplx(Real(k + 1), Real(0.4) * Real(k + 1));
    // Upper-bidiagonal: non-normal, but eigenvalues are exactly the diagonal.
    auto matvec = [&](const Cplx* x, Cplx* y) {
      for (int i = 0; i < n; ++i) {
        y[i] = diag[i] * x[i];
        if (i + 1 < n) y[i] += Cplx(Real(0.3), Real(-0.1)) * x[i + 1];
      }
    };

    const int          lworkl = 3 * ncv * ncv + 5 * ncv;
    std::vector<Cplx>  resid(n), v(static_cast<std::size_t>(n) * ncv), workd(3 * n), workc(ncv), workl(lworkl);
    std::vector<Real>  rwork(ncv);
    std::array<int, 11> iparam{};
    std::array<int, 14> ipntr{};
    iparam[0] = 1;    // exact shifts
    iparam[2] = 300;  // maxiter
    iparam[6] = 1;    // mode 1 (standard)
    Real                tol  = tol0;
    int                 info = 0;
    arnoldi::SerialComm comm;

    arnoldi::detail::cnaupd<Cplx>("I", n, "LM", nev, tol, resid.data(), ncv, v.data(), n, iparam.data(), ipntr.data(),
                                  workd.data(), workc.data(), workl.data(), lworkl, rwork.data(), info, matvec,
                                  [](const Cplx*, Cplx*) {}, comm);
    REQUIRE(info == 0);
    int nconv = iparam[4];
    CHECK(nconv >= nev);

    // Converged Ritz values: workl ritz region (ih=0, ritz=ldh*ncv=ncv*ncv).
    const int         ritz_off = ncv * ncv;
    std::vector<Cplx> got(workl.begin() + ritz_off, workl.begin() + ritz_off + nconv);

    // Expected: the nev largest-magnitude diagonal entries.
    std::vector<Cplx> expect(diag);
    std::sort(expect.begin(), expect.end(), [](const Cplx& a, const Cplx& b) { return std::abs(a) > std::abs(b); });
    expect.resize(nev);

    for (int i = 0; i < nev; ++i) {
      Real best = std::numeric_limits<Real>::max();
      for (const auto& g : got) best = std::min(best, std::abs(g - expect[i]));
      INFO("expected eigenvalue " << i << " (" << std::real(expect[i]) << "," << std::imag(expect[i]) << ") min-dist " << best);
      CHECK(best < etol);
    }
  }

  // Drive a full cnaupd + cneupd (rvec) solve. `op` applies OP*x (which is
  // A, M^{-1}A, or (A-sigma)^{-1} depending on mode); `bop` applies B*x.
  template <typename Cplx, typename OP, typename BOP>
  void run_solve(int n, int nev, int ncv, const char* bmat, const char* which, int mode, Cplx sigma, OP&& op, BOP&& bop,
                 std::vector<Cplx>& d_out, std::vector<Cplx>& z_out, int& nconv_out, typename Cplx::value_type tol0) {
    using Real          = typename Cplx::value_type;
    const int           lworkl = 3 * ncv * ncv + 5 * ncv;
    std::vector<Cplx>   resid(n), v(static_cast<std::size_t>(n) * ncv), workd(3 * n), workc(ncv), workl(lworkl), workev(2 * ncv);
    std::vector<Real>   rwork(ncv);
    std::array<int, 11> iparam{};
    std::array<int, 14> ipntr{};
    iparam[0] = 1;
    iparam[2] = 500;
    iparam[6] = mode;
    Real                tol  = tol0;
    int                 info = 0;
    arnoldi::SerialComm comm;

    arnoldi::detail::cnaupd<Cplx>(bmat, n, which, nev, tol, resid.data(), ncv, v.data(), n, iparam.data(), ipntr.data(),
                                  workd.data(), workc.data(), workl.data(), lworkl, rwork.data(), info, op, bop, comm);
    REQUIRE(info == 0);
    nconv_out = iparam[4];

    d_out.assign(nev, Cplx(0));
    z_out.assign(static_cast<std::size_t>(n) * nev, Cplx(0));
    int info2 = 0;
    arnoldi::detail::cneupd<Cplx>(true, "A", d_out.data(), z_out.data(), n, sigma, workev.data(), bmat, n, which, nev, tol,
                                  resid.data(), ncv, v.data(), n, iparam.data(), ipntr.data(), workd.data(), workl.data(),
                                  lworkl, rwork.data(), info2);
    REQUIRE(info2 == 0);
  }

  // Largest-magnitude residual ||A z_i - d_i z_i|| / ||z_i|| over i<nev.
  template <typename Cplx, typename ApplyA>
  typename Cplx::value_type eigvec_residual(int n, int nev, const std::vector<Cplx>& d, const std::vector<Cplx>& z, ApplyA&& A) {
    using Real = typename Cplx::value_type;
    std::vector<Cplx> Az(n);
    Real              worst = 0;
    for (int i = 0; i < nev; ++i) {
      A(&z[static_cast<std::size_t>(i) * n], Az.data());
      Real rn = 0, zn = 0;
      for (int k = 0; k < n; ++k) {
        rn += std::norm(Az[k] - d[i] * z[i * n + k]);
        zn += std::norm(z[i * n + k]);
      }
      worst = std::max(worst, std::sqrt(rn) / std::sqrt(zn));
    }
    return worst;
  }

  // ---- cneupd mode 1: standard problem, eigenvalues + eigenvectors.
  template <typename Cplx>
  void run_cneupd_mode1() {
    using Real = typename Cplx::value_type;
    const int  n = 30, nev = 4, ncv = 12;
    const Real tol0 = std::is_same_v<Real, double> ? Real(1e-10) : Real(1e-6);
    const Real etol = std::is_same_v<Real, double> ? Real(1e-7) : Real(1e-2);

    std::vector<Cplx> diag(n);
    for (int k = 0; k < n; ++k) diag[k] = Cplx(Real(k + 1), Real(0.4) * Real(k + 1));
    auto applyA = [&](const Cplx* x, Cplx* y) {
      for (int i = 0; i < n; ++i) {
        y[i] = diag[i] * x[i];
        if (i + 1 < n) y[i] += Cplx(Real(0.3), Real(-0.1)) * x[i + 1];
      }
    };

    std::vector<Cplx> d, z;
    int               nconv = 0;
    run_solve<Cplx>(n, nev, ncv, "I", "LM", 1, Cplx(0), applyA, [](const Cplx*, Cplx*) {}, d, z, nconv, tol0);
    CHECK(nconv >= nev);

    std::vector<Cplx> expect(diag);
    std::sort(expect.begin(), expect.end(), [](const Cplx& a, const Cplx& b) { return std::abs(a) > std::abs(b); });
    expect.resize(nev);
    for (int i = 0; i < nev; ++i) {
      Real best = std::numeric_limits<Real>::max();
      for (const auto& g : d) best = std::min(best, std::abs(g - expect[i]));
      CHECK(best < etol);
    }
    INFO("mode1 eigenvector residual");
    CHECK(eigvec_residual<Cplx>(n, nev, d, z, applyA) < etol);
  }

  // ---- cneupd mode 3: shift-invert on a diagonal A (so (A-sigma)^{-1} is
  //      trivial). Finds the eigenvalues of A nearest sigma.
  template <typename Cplx>
  void run_cneupd_mode3() {
    using Real = typename Cplx::value_type;
    const int  n = 24, nev = 3, ncv = 10;
    const Real tol0  = std::is_same_v<Real, double> ? Real(1e-10) : Real(1e-6);
    const Real etol  = std::is_same_v<Real, double> ? Real(1e-6) : Real(1e-2);
    const Cplx sigma(Real(5.3), Real(2.0));

    std::vector<Cplx> diag(n);
    for (int k = 0; k < n; ++k) diag[k] = Cplx(Real(k + 1), Real(0.7) * Real((k % 5) + 1));
    auto applyA   = [&](const Cplx* x, Cplx* y) { for (int i = 0; i < n; ++i) y[i] = diag[i] * x[i]; };
    auto shinvert = [&](const Cplx* x, Cplx* y) { for (int i = 0; i < n; ++i) y[i] = x[i] / (diag[i] - sigma); };

    std::vector<Cplx> d, z;
    int               nconv = 0;
    run_solve<Cplx>(n, nev, ncv, "I", "LM", 3, sigma, shinvert, [](const Cplx*, Cplx*) {}, d, z, nconv, tol0);
    CHECK(nconv >= nev);

    // Expected: nev eigenvalues of A nearest sigma.
    std::vector<Cplx> expect(diag);
    std::sort(expect.begin(), expect.end(),
              [&](const Cplx& a, const Cplx& b) { return std::abs(a - sigma) < std::abs(b - sigma); });
    expect.resize(nev);
    for (int i = 0; i < nev; ++i) {
      Real best = std::numeric_limits<Real>::max();
      for (const auto& g : d) best = std::min(best, std::abs(g - expect[i]));
      INFO("mode3 expected nearest-sigma eigenvalue " << i << " min-dist " << best);
      CHECK(best < etol);
    }
    INFO("mode3 eigenvector residual");
    CHECK(eigvec_residual<Cplx>(n, nev, d, z, applyA) < etol);
  }

  // ---- cneupd mode 2: generalized A x = lambda M x, regular inverse
  //      (OP = M^{-1} A, B = M), diagonal A and SPD diagonal M.
  template <typename Cplx>
  void run_cneupd_mode2() {
    using Real = typename Cplx::value_type;
    const int  n = 24, nev = 3, ncv = 10;
    const Real tol0 = std::is_same_v<Real, double> ? Real(1e-10) : Real(1e-6);
    const Real etol = std::is_same_v<Real, double> ? Real(1e-6) : Real(2e-2);

    std::vector<Cplx> a(n);
    std::vector<Real> m(n);
    for (int k = 0; k < n; ++k) {
      a[k] = Cplx(Real(k + 1), Real(0.3) * Real(k + 1));
      m[k] = Real(1) + Real(0.5) * Real(k % 3);  // SPD
    }
    auto applyA = [&](const Cplx* x, Cplx* y) { for (int i = 0; i < n; ++i) y[i] = a[i] * x[i]; };
    auto opMinvA = [&](const Cplx* x, Cplx* y) { for (int i = 0; i < n; ++i) y[i] = (a[i] / m[i]) * x[i]; };
    auto bopM    = [&](const Cplx* x, Cplx* y) { for (int i = 0; i < n; ++i) y[i] = m[i] * x[i]; };

    std::vector<Cplx> d, z;
    int               nconv = 0;
    run_solve<Cplx>(n, nev, ncv, "G", "LM", 2, Cplx(0), opMinvA, bopM, d, z, nconv, tol0);
    CHECK(nconv >= nev);

    // Eigenvalues lambda_k = a_k / m_k; expect nev largest-magnitude.
    std::vector<Cplx> lam(n);
    for (int k = 0; k < n; ++k) lam[k] = a[k] / m[k];
    std::vector<Cplx> expect(lam);
    std::sort(expect.begin(), expect.end(), [](const Cplx& x, const Cplx& y) { return std::abs(x) > std::abs(y); });
    expect.resize(nev);
    for (int i = 0; i < nev; ++i) {
      Real best = std::numeric_limits<Real>::max();
      for (const auto& g : d) best = std::min(best, std::abs(g - expect[i]));
      CHECK(best < etol);
    }

    // Generalized residual ||A z_i - d_i M z_i|| / ||z_i||.
    std::vector<Cplx> Az(n);
    Real              worst = 0;
    for (int i = 0; i < nev; ++i) {
      applyA(&z[static_cast<std::size_t>(i) * n], Az.data());
      Real rn = 0, zn = 0;
      for (int k = 0; k < n; ++k) {
        rn += std::norm(Az[k] - d[i] * (m[k] * z[i * n + k]));
        zn += std::norm(z[i * n + k]);
      }
      worst = std::max(worst, std::sqrt(rn) / std::sqrt(zn));
    }
    INFO("mode2 generalized eigenvector residual " << worst);
    CHECK(worst < etol);
  }

}  // namespace

TEST_CASE("cneigh complex double", "[cnonsym][cneigh]") { run_cneigh<std::complex<double>>(); }
TEST_CASE("cneigh complex float", "[cnonsym][cneigh]") { run_cneigh<std::complex<float>>(); }
TEST_CASE("cnaitr complex double", "[cnonsym][cnaitr]") { run_cnaitr<std::complex<double>>(); }
TEST_CASE("cnaitr complex float", "[cnonsym][cnaitr]") { run_cnaitr<std::complex<float>>(); }
TEST_CASE("csortc complex double", "[cnonsym][csortc]") { run_csortc<std::complex<double>>(); }
TEST_CASE("csortc complex float", "[cnonsym][csortc]") { run_csortc<std::complex<float>>(); }
TEST_CASE("cngets complex double", "[cnonsym][cngets]") { run_cngets<std::complex<double>>(); }
TEST_CASE("cngets complex float", "[cnonsym][cngets]") { run_cngets<std::complex<float>>(); }
TEST_CASE("cnapps complex double", "[cnonsym][cnapps]") { run_cnapps<std::complex<double>>(); }
TEST_CASE("cnapps complex float", "[cnonsym][cnapps]") { run_cnapps<std::complex<float>>(); }
TEST_CASE("cnaupd complex double", "[cnonsym][cnaupd]") { run_cnaupd<std::complex<double>>(); }
TEST_CASE("cnaupd complex float", "[cnonsym][cnaupd]") { run_cnaupd<std::complex<float>>(); }
TEST_CASE("cneupd mode1 complex double", "[cnonsym][cneupd]") { run_cneupd_mode1<std::complex<double>>(); }
TEST_CASE("cneupd mode1 complex float", "[cnonsym][cneupd]") { run_cneupd_mode1<std::complex<float>>(); }
TEST_CASE("cneupd mode3 shift-invert complex double", "[cnonsym][cneupd]") { run_cneupd_mode3<std::complex<double>>(); }
TEST_CASE("cneupd mode3 shift-invert complex float", "[cnonsym][cneupd]") { run_cneupd_mode3<std::complex<float>>(); }
TEST_CASE("cneupd mode2 generalized complex double", "[cnonsym][cneupd]") { run_cneupd_mode2<std::complex<double>>(); }
TEST_CASE("cneupd mode2 generalized complex float", "[cnonsym][cneupd]") { run_cneupd_mode2<std::complex<float>>(); }
