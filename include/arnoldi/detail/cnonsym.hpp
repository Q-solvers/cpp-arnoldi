#ifndef ARNOLDI_DETAIL_CNONSYM_HPP
#define ARNOLDI_DETAIL_CNONSYM_HPP

// Complex non-Hermitian Arnoldi driver (port of ARPACK znaupd / zneupd).
//
// This is the complex sibling of nonsym.hpp. It reuses the existing
// infrastructure wherever possible:
//   - getv0           (already Scalar-templated; serves as zgetv0)
//   - cneigh          (eig.hpp; complex Hessenberg Ritz values + estimates)
//   - Ops<Scalar>     (complex BLAS-1/2 + the lahqr_cmplx / trevc_cmplx aux)
//   - prdotc / pnrm2  (MPI-aware complex inner product / norm)
//   - sortc           (sort.hpp; complex Ritz-value ordering)
//
// Because complex arithmetic produces an upper-triangular Schur form, the
// complex path is structurally simpler than nonsym.hpp: there is no real
// double-shift bulge chase and no complex-conjugate-pair bookkeeping. The
// function naming carries a leading 'c' (cnaitr, cnapps, ...) to denote the
// complex family and to coexist with the real nonsym.hpp routines.
//
// Phase 1 implements the Arnoldi factorization (cnaitr) and relies on the
// complex Hessenberg eigensolver cneigh; the restart loop (cnapps / cngets /
// cnaup2), the driver (cnaupd) and the eigenvector reconstruction (cneupd)
// arrive in later phases.

#include <algorithm>
#include <arnoldi/comm.hpp>
#include <arnoldi/detail/debug.hpp>
#include <arnoldi/detail/eig.hpp>
#include <arnoldi/detail/getv0.hpp>
#include <arnoldi/detail/helpers.hpp>
#include <arnoldi/detail/ops.hpp>
#include <arnoldi/detail/sort.hpp>
#include <arnoldi/detail/stats.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

namespace arnoldi::detail {

  // cnaitr — complex Arnoldi iteration. Extends the factorization
  //   A * V_{k} = V_{k} * H_{k} + r_{k} * e_{k}^H
  // from step k by np steps. Mirrors naitr (nonsym.hpp) with complex
  // arithmetic: Hermitian transpose ('C') in the Gram-Schmidt projection,
  // complex H, and complex inner products / norms. The subdiagonal entries of
  // H are the (real, non-negative) B-norms, stored in the complex H.
  template <typename Scalar, typename Backend = detail::CpuBackend, typename OP, typename BOP, typename Comm>
  void cnaitr(detail::BackendRef<Backend> bref, const char* bmat, int n, int k, int np, [[maybe_unused]] int nb, Scalar* resid,
              detail::real_t<Scalar>& rnorm, Scalar* v, int ldv, Scalar* h, int ldh, Scalar* workd, Scalar* workc, int& info,
              OP&& op, BOP&& bop, const Comm& comm) {
    using Real         = detail::real_t<Scalar>;
    const int ipj = 0, irj = n, ivj = 2 * n;

    Real      unfl = detail::Ops<Scalar>::lamch("safe minimum");
    Real      ovfl = Real(1) / unfl;
    detail::Ops<Scalar>::labad(unfl, ovfl);
    Real   ulp    = detail::Ops<Scalar>::lamch("precision");
    Real   smlnum = unfl * (Real(n) / ulp);

    int    msglvl = detail::debug.aitr;
    double t0, t1, t2, t3, t4, t5;
    detail::arscnd(t0);
    info = 0;

    for (int j = k + 1; j <= k + np; ++j) {
      if (msglvl > 1) {
        int jj = j;
        detail::debug.ivout(1, &jj, "_naitr: generating Arnoldi vector number");
        detail::debug.vout(1, &rnorm, "_naitr: B-norm of the current residual is");
      }

      Real betaj  = rnorm;
      bool rstart = false;

      if (rnorm <= Real(0)) {
        if (msglvl > 0) {
          int jj = j;
          detail::debug.ivout(1, &jj, "_naitr: ****** RESTART AT STEP ******");
        }
        betaj = Real(0);
        detail::stats.nrstrt++;
        rstart = true;

        int ierr = -1;
        for (int itry = 1; itry <= 3; ++itry) {
          getv0<Scalar, Backend>(bref, bmat, itry, false, n, j, v, ldv, resid, rnorm, workd, workc, ierr, op, bop, comm);
          if (ierr >= 0) break;
        }
        if (ierr < 0) {
          info = j - 1;
          detail::arscnd(t1);
          detail::stats.aitr += (t1 - t0);
          return;
        }
      }

      detail::Ops<Scalar, Backend>::copy(bref, n, resid, 1, &v[(j - 1) * ldv], 1);
      if (rnorm >= unfl) {
        Real temp1 = Real(1) / rnorm;
        detail::Ops<Scalar, Backend>::rscal(bref, n, temp1, &v[(j - 1) * ldv], 1);
        detail::Ops<Scalar, Backend>::rscal(bref, n, temp1, &workd[ipj], 1);
      } else {
        int  ione = 1;
        int  infol;
        Real done = Real(1);
        detail::Ops<Scalar, Backend>::lascl_(bref, "General", &ione, &ione, &rnorm, &done, &n, &ione, &v[(j - 1) * ldv], &n,
                                             &infol);
        detail::Ops<Scalar, Backend>::lascl_(bref, "General", &ione, &ione, &rnorm, &done, &n, &ione, &workd[ipj], &n, &infol);
      }

      detail::stats.nopx++;
      detail::arscnd(t2);
      detail::Ops<Scalar, Backend>::copy(bref, n, &v[(j - 1) * ldv], 1, &workd[ivj], 1);
      op(&workd[ivj], &workd[irj]);
      detail::arscnd(t3);
      detail::stats.mvopx += (t3 - t2);

      detail::Ops<Scalar, Backend>::copy(bref, n, &workd[irj], 1, resid, 1);

      // B-multiply w = OP*v_j (or copy through if bmat='I').
      detail::arscnd(t2);
      if (bmat[0] == 'G') {
        detail::stats.nbx++;
        bop(&workd[irj], &workd[ipj]);
      } else {
        detail::Ops<Scalar, Backend>::copy(bref, n, resid, 1, &workd[ipj], 1);
      }
      if (bmat[0] == 'G') {
        detail::arscnd(t3);
        detail::stats.mvbx += (t3 - t2);
      }

      Real wnorm;
      if (bmat[0] == 'G') {
        wnorm = std::sqrt(std::abs(detail::prdotc<Scalar, Backend>(bref, comm, n, resid, 1, &workd[ipj], 1)));
      } else {
        wnorm = detail::pnrm2<Scalar, Backend>(bref, comm, n, resid, 1);
      }

      // h(:,j) = V^H * B*w ;  resid -= V * h(:,j)
      detail::Ops<Scalar, Backend>::gemv(bref, detail::Ops<Scalar, Backend>::herm_trans(), n, j, Scalar(1), v, ldv, &workd[ipj],
                                         1, Scalar(0), &h[(j - 1) * ldh], 1);
      detail::backend_allreduce(bref, comm, &h[(j - 1) * ldh], j);
      detail::Ops<Scalar, Backend>::gemv(bref, "N", n, j, Scalar(-1), v, ldv, &h[(j - 1) * ldh], 1, Scalar(1), resid, 1);

      if (j > 1) h[(j - 2) * ldh + (j - 1)] = Scalar(betaj);

      detail::arscnd(t4);

      detail::arscnd(t2);
      if (bmat[0] == 'G') {
        detail::stats.nbx++;
        detail::Ops<Scalar, Backend>::copy(bref, n, resid, 1, &workd[irj], 1);
        bop(&workd[irj], &workd[ipj]);
      } else {
        detail::Ops<Scalar, Backend>::copy(bref, n, resid, 1, &workd[ipj], 1);
      }
      if (bmat[0] == 'G') {
        detail::arscnd(t3);
        detail::stats.mvbx += (t3 - t2);
      }

      if (bmat[0] == 'G') {
        rnorm = std::sqrt(std::abs(detail::prdotc<Scalar, Backend>(bref, comm, n, resid, 1, &workd[ipj], 1)));
      } else {
        rnorm = detail::pnrm2<Scalar, Backend>(bref, comm, n, resid, 1);
      }

      if (rnorm <= Real(0.717) * wnorm) {
        detail::stats.nrorth++;
        for (int iter = 0; iter <= 1; ++iter) {
          if (msglvl > 2) {
            Real xtemp[2] = {wnorm, rnorm};
            detail::debug.vout(2, xtemp, "_naitr: re-orthonalization; wnorm and rnorm are");
            detail::debug.vout(j, &h[(j - 1) * ldh], "_naitr: j-th column of H");
          }

          detail::Ops<Scalar, Backend>::gemv(bref, detail::Ops<Scalar, Backend>::herm_trans(), n, j, Scalar(1), v, ldv,
                                             &workd[ipj], 1, Scalar(0), workc, 1);
          detail::backend_allreduce(bref, comm, workc, j);
          detail::Ops<Scalar, Backend>::gemv(bref, "N", n, j, Scalar(-1), v, ldv, workc, 1, Scalar(1), resid, 1);
          detail::Ops<Scalar, Backend>::axpy(bref, j, Scalar(1), workc, 1, &h[(j - 1) * ldh], 1);

          detail::arscnd(t2);
          Real rnorm1;
          if (bmat[0] == 'G') {
            detail::stats.nbx++;
            detail::Ops<Scalar, Backend>::copy(bref, n, resid, 1, &workd[irj], 1);
            bop(&workd[irj], &workd[ipj]);
          } else {
            detail::Ops<Scalar, Backend>::copy(bref, n, resid, 1, &workd[ipj], 1);
          }
          if (bmat[0] == 'G') {
            detail::arscnd(t3);
            detail::stats.mvbx += (t3 - t2);
          }

          if (bmat[0] == 'G') {
            rnorm1 = std::sqrt(std::abs(detail::prdotc<Scalar, Backend>(bref, comm, n, resid, 1, &workd[ipj], 1)));
          } else {
            rnorm1 = detail::pnrm2<Scalar, Backend>(bref, comm, n, resid, 1);
          }

          if (msglvl > 0 && iter > 0) {
            int jj = j;
            detail::debug.ivout(1, &jj, "_naitr: Iterative refinement for Arnoldi residual");
            if (msglvl > 2) {
              Real xtemp2[2] = {rnorm, rnorm1};
              detail::debug.vout(2, xtemp2, "_naitr: iterative refinement ; rnorm and rnorm1 are");
            }
          }

          if (rnorm1 > Real(0.717) * rnorm) {
            rnorm = rnorm1;
            break;
          }
          detail::stats.nitref++;
          rnorm = rnorm1;
          if (iter == 1) {
            detail::Ops<Scalar, Backend>::zero(bref, n, resid);
            rnorm = Real(0);
          }
        }
      }

      rstart = false;
      (void)rstart;
      detail::arscnd(t5);
      detail::stats.itref += (t5 - t4);
    }

    // Zero small sub-diagonal entries (uses a real work array for lanhs).
    detail::arscnd(t1);
    detail::stats.aitr += (t1 - t0);
    for (int i = std::max(1, k); i <= k + np - 1; i++) {
      Real tst1 = std::abs(h[(i - 1) * ldh + (i - 1)]) + std::abs(h[i * ldh + i]);
      if (tst1 == Real(0)) {
        int kknp = k + np;
        tst1     = detail::Ops<Scalar>::lanhs("1", kknp, h, ldh, reinterpret_cast<Real*>(&workd[n]));
      }
      if (std::abs(h[(i - 1) * ldh + i]) <= std::max(ulp * tst1, smlnum)) h[(i - 1) * ldh + i] = Scalar(0);
    }

    if (msglvl > 2) {
      int knp = k + np;
      detail::debug.mout(knp, knp, h, ldh, "_naitr: Final upper Hessenberg matrix H of order K+NP");
    }
  }

  // cnaitr no-BackendRef overload — defaults to CpuBackend for the historical
  // public callback API (tests, examples). Mirrors getv0's convenience form.
  template <typename Scalar, typename OP, typename BOP, typename Comm>
  void cnaitr(const char* bmat, int n, int k, int np, int nb, Scalar* resid, detail::real_t<Scalar>& rnorm, Scalar* v, int ldv,
              Scalar* h, int ldh, Scalar* workd, Scalar* workc, int& info, OP&& op, BOP&& bop, const Comm& comm) {
    cnaitr<Scalar, detail::CpuBackend>(detail::BackendRef<detail::CpuBackend>{}, bmat, n, k, np, nb, resid, rnorm, v, ldv, h, ldh,
                                       workd, workc, info, std::forward<OP>(op), std::forward<BOP>(bop), comm);
  }

  // cnapps — apply np implicit complex shifts to a (kev+np)-step factorization,
  // compressing it to kev steps (port of ARPACK znapps). The complex sibling of
  // napps (nonsym.hpp); structurally simpler — single complex-Givens shifts, no
  // double-shift Householder branch, no conjugate-pair (cconj) bookkeeping, and
  // kev is never modified.
  //
  // Backend split mirrors napps: the ncv^2-sized h / q rotations are raw host
  // loops (no bref), and only the closing V*Q assembly on the length-n v /
  // resid / workd goes through the backend. No comm: q is replicated and V*Q is
  // row-local, so this is MPI-correct as written.
  //
  // rwork is a real scratch array (length >= kev+np) used by lanhs; workd is a
  // complex length->=2n scratch for the V*Q assembly.
  template <typename Scalar, typename Backend = detail::CpuBackend>
  void cnapps(detail::BackendRef<Backend> bref, int n, int kev, int np, Scalar* shift, Scalar* v, int ldv, Scalar* h, int ldh,
              Scalar* resid, Scalar* q, int ldq, detail::real_t<Scalar>* rwork, Scalar* workd) {
    using Real = detail::real_t<Scalar>;

    Real unfl = detail::Ops<Scalar>::lamch("safe minimum");
    Real ovfl = Real(1) / unfl;
    detail::Ops<Scalar>::labad(unfl, ovfl);
    Real   ulp    = detail::Ops<Scalar>::lamch("precision");
    Real   smlnum = unfl * (Real(n) / ulp);

    double t0, t1;
    detail::arscnd(t0);
    int msglvl = detail::debug.apps;
    int kplusp = kev + np;

    Scalar czero = Scalar(0), cone = Scalar(1);
    detail::Ops<Scalar>::laset_("All", &kplusp, &kplusp, &czero, &cone, q, &ldq);

    if (np == 0) {
      detail::arscnd(t1);
      detail::stats.apps += (t1 - t0);
      return;
    }

    // |Re| + |Im| magnitude bound (ARPACK zabs1).
    auto zabs1 = [](Scalar z) { return std::abs(std::real(z)) + std::abs(std::imag(z)); };

    for (int jj = 1; jj <= np; jj++) {
      Scalar sigma = shift[jj - 1];

      if (msglvl > 2) {
        detail::debug.ivout(1, &jj, "_napps: shift number.");
        detail::debug.vout(1, &sigma, "_napps: Value of the shift ");
      }

      int istart = 1;
      while (true) {
        // Locate the end of the current unreduced block (matrix splitting).
        int  iend  = kplusp;
        bool split = false;
        for (int i = istart; i <= kplusp - 1; i++) {
          Real tst1 = zabs1(h[(i - 1) * ldh + (i - 1)]) + zabs1(h[i * ldh + i]);
          if (tst1 == Real(0)) {
            int kk = kplusp - jj + 1;
            tst1   = detail::Ops<Scalar>::lanhs("1", kk, h, ldh, rwork);
          }
          if (std::abs(std::real(h[(i - 1) * ldh + i])) <= std::max(ulp * tst1, smlnum)) {
            if (msglvl > 0) {
              detail::debug.ivout(1, &i, "_napps: matrix splitting at row/column no.");
              detail::debug.ivout(1, &jj, "_napps: matrix splitting with shift number.");
              detail::debug.vout(1, &h[(i - 1) * ldh + i], "_napps: off diagonal element.");
            }
            iend                 = i;
            h[(i - 1) * ldh + i] = czero;
            split                = true;
            break;
          }
        }
        if (!split) iend = kplusp;

        if (msglvl > 2) {
          detail::debug.ivout(1, &istart, "_napps: Start of current block ");
          detail::debug.ivout(1, &iend, "_napps: End of current block ");
        }

        // Skip a 1x1 block or any block past the wanted set.
        if (!(istart == iend || istart > kev)) {
          Scalar h11 = h[(istart - 1) * ldh + (istart - 1)];
          Scalar h21 = h[(istart - 1) * ldh + istart];
          Scalar f   = h11 - sigma;
          Scalar g   = h21;

          for (int i = istart; i <= iend - 1; i++) {
            Real   c;
            Scalar s, r;
            detail::Ops<Scalar>::lartg_cmplx(&f, &g, &c, &s, &r);
            if (i > istart) {
              h[(i - 2) * ldh + (i - 1)] = r;      // h(i,i-1)
              h[(i - 2) * ldh + i]       = czero;  // h(i+1,i-1)
            }

            // H <- G' * H : rotate rows i, i+1 over columns i..kplusp.
            for (int j = i; j <= kplusp; j++) {
              Scalar t                   = c * h[(j - 1) * ldh + (i - 1)] + s * h[(j - 1) * ldh + i];
              h[(j - 1) * ldh + i]       = -std::conj(s) * h[(j - 1) * ldh + (i - 1)] + c * h[(j - 1) * ldh + i];
              h[(j - 1) * ldh + (i - 1)] = t;
            }

            // H <- H * G : rotate columns i, i+1 over rows 1..min(i+2,iend).
            for (int j = 1; j <= std::min(i + 2, iend); j++) {
              Scalar t                   = c * h[(i - 1) * ldh + (j - 1)] + std::conj(s) * h[i * ldh + (j - 1)];
              h[i * ldh + (j - 1)]       = -s * h[(i - 1) * ldh + (j - 1)] + c * h[i * ldh + (j - 1)];
              h[(i - 1) * ldh + (j - 1)] = t;
            }

            // Q <- Q * G : accumulate over rows 1..min(i+jj,kplusp).
            for (int j = 1; j <= std::min(i + jj, kplusp); j++) {
              Scalar t                   = c * q[(i - 1) * ldq + (j - 1)] + std::conj(s) * q[i * ldq + (j - 1)];
              q[i * ldq + (j - 1)]       = -s * q[(i - 1) * ldq + (j - 1)] + c * q[i * ldq + (j - 1)];
              q[(i - 1) * ldq + (j - 1)] = t;
            }

            if (i < iend - 1) {
              f = h[(i - 1) * ldh + i];        // h(i+1,i)
              g = h[(i - 1) * ldh + (i + 1)];  // h(i+2,i)
            }
          }
        }

        istart = iend + 1;
        if (iend >= kplusp) break;
      }
    }

    // Similarity transform so the compressed H has non-negative real
    // subdiagonals (rotate away the residual phase on each subdiagonal).
    for (int j = 1; j <= kev; j++) {
      Scalar hsub = h[(j - 1) * ldh + j];  // h(j+1,j)
      if (std::real(hsub) < Real(0) || std::imag(hsub) != Real(0)) {
        Scalar t = hsub / std::abs(hsub);
        detail::Ops<Scalar>::scal(kplusp - j + 1, std::conj(t), &h[(j - 1) * ldh + j], ldh);
        detail::Ops<Scalar>::scal(std::min(j + 2, kplusp), t, &h[j * ldh], 1);
        detail::Ops<Scalar>::scal(std::min(j + np + 1, kplusp), t, &q[j * ldq], 1);
        h[(j - 1) * ldh + j] = Scalar(std::real(h[(j - 1) * ldh + j]), Real(0));
      }
    }

    // Zero negligible subdiagonals of the compressed Hessenberg.
    for (int i = 1; i <= kev; i++) {
      Real tst1 = zabs1(h[(i - 1) * ldh + (i - 1)]) + zabs1(h[i * ldh + i]);
      if (tst1 == Real(0)) tst1 = detail::Ops<Scalar>::lanhs("1", kev, h, ldh, rwork);
      if (std::real(h[(i - 1) * ldh + i]) <= std::max(ulp * tst1, smlnum)) h[(i - 1) * ldh + i] = czero;
    }

    // (kev+1)-st column of V*Q -> workd[n..2n) (needed for the residual update
    // since h(kev+1,kev) need not be exactly zero in finite precision).
    if (std::real(h[(kev - 1) * ldh + kev]) > Real(0))
      detail::Ops<Scalar, Backend>::gemv(bref, "N", n, kplusp, cone, v, ldv, &q[kev * ldq], 1, czero, &workd[n], 1);

    // Columns 1..kev of V*Q, computed back-to-front into v(:,kplusp-kev+1:).
    for (int i = 1; i <= kev; i++) {
      detail::Ops<Scalar, Backend>::gemv(bref, "N", n, kplusp - i + 1, cone, v, ldv, &q[(kev - i) * ldq], 1, czero, workd, 1);
      detail::Ops<Scalar, Backend>::copy(bref, n, workd, 1, &v[(kplusp - i) * ldv], 1);
    }

    detail::Ops<Scalar, Backend>::lacpy("A", n, kev, &v[(kplusp - kev) * ldv], ldv, v, ldv);

    if (std::real(h[(kev - 1) * ldh + kev]) > Real(0))
      detail::Ops<Scalar, Backend>::copy(bref, n, &workd[n], 1, &v[kev * ldv], 1);

    // Residual update:  r <- sigmak*r + betak*v(:,kev+1).
    detail::Ops<Scalar, Backend>::scal(bref, n, q[(kev - 1) * ldq + (kplusp - 1)], resid, 1);
    if (std::real(h[(kev - 1) * ldh + kev]) > Real(0))
      detail::Ops<Scalar, Backend>::axpy(bref, n, h[(kev - 1) * ldh + kev], &v[kev * ldv], 1, resid, 1);

    if (msglvl > 1) {
      detail::debug.vout(1, &q[(kev - 1) * ldq + (kplusp - 1)], "_napps: sigmak = (e_{kev+p}^T*Q)*e_{kev}");
      detail::debug.vout(1, &h[(kev - 1) * ldh + kev], "_napps: betak = e_{kev+1}^T*H*e_{kev}");
      detail::debug.ivout(1, &kev, "_napps: Order of the final Hessenberg matrix ");
      if (msglvl > 2) detail::debug.mout(kev, kev, h, ldh, "_napps: updated Hessenberg matrix H for next iteration");
    }

    detail::arscnd(t1);
    detail::stats.apps += (t1 - t0);
  }

  // cnapps no-BackendRef overload — defaults to CpuBackend (tests, examples).
  template <typename Scalar>
  void cnapps(int n, int kev, int np, Scalar* shift, Scalar* v, int ldv, Scalar* h, int ldh, Scalar* resid, Scalar* q, int ldq,
              detail::real_t<Scalar>* rwork, Scalar* workd) {
    cnapps<Scalar, detail::CpuBackend>(detail::BackendRef<detail::CpuBackend>{}, n, kev, np, shift, v, ldv, h, ldh, resid, q, ldq,
                                       rwork, workd);
  }

  // cnaup2 — complex non-Hermitian IRA driver (port of ARPACK znaup2). The
  // complex sibling of naup2 (nonsym.hpp): single complex Ritz array (no
  // ritzr/ritzi split), complex Ritz estimates, no conjugate-pair (numcnv)
  // bookkeeping, and a real rwork for the LAPACK aux. MPI lives here: the
  // residual B-norm uses the comm-aware prdotc / pnrm2.
  template <typename Scalar, typename Backend = detail::CpuBackend, typename OP, typename BOP, typename Comm>
  void cnaup2(detail::BackendRef<Backend> bref, const char* bmat, int n, const char* which, int& nev, int& np,
              detail::real_t<Scalar> tol, Scalar* resid, int mode, [[maybe_unused]] int iupd, int ishift, int& mxiter,
              Scalar* v, int ldv,
              Scalar* h, int ldh, Scalar* ritz, Scalar* bounds, Scalar* q, int ldq, Scalar* workl,
              detail::real_t<Scalar>* rwork, Scalar* workd, Scalar* workc, int& info, OP&& op, BOP&& bop, const Comm& comm) {
    using Real = detail::real_t<Scalar>;
    double t0, t1, t2, t3;
    detail::arscnd(t0);
    int  msglvl = detail::debug.aup2;

    Real eps23  = detail::Ops<Scalar>::lamch("Epsilon-Machine");
    eps23       = std::pow(eps23, Real(2.0 / 3.0));

    int  nev0   = nev;
    int  np0    = np;
    int  kplusp = nev + np;
    int  nconv  = 0;
    int  iter   = 0;
    Real rnorm  = 0;
    int  ierr;
    char wprime[3];

    bool initv = (info != 0);
    if (initv) info = 0;

    const auto end_cnaup2 = [&]() {
      detail::arscnd(t1);
      detail::stats.aup2 = t1 - t0;
    };

    getv0<Scalar, Backend>(bref, bmat, 1, initv, n, 1, v, ldv, resid, rnorm, workd, workc, info, op, bop, comm);
    if (rnorm == Real(0)) {
      info = -9;
      end_cnaup2();
      return;
    }

    cnaitr<Scalar, Backend>(bref, bmat, n, 0, nev, mode, resid, rnorm, v, ldv, h, ldh, workd, workc, info, op, bop, comm);
    if (info > 0) {
      np     = info;
      mxiter = iter;
      info   = -9999;
      end_cnaup2();
      return;
    }

    // Unbounded: the `iter > mxiter` test in the convergence-exit block below
    // terminates the loop (matching ARPACK znaup2), so a maxiter exhaustion
    // routes through that block and reports nconv — not a leftover np.
    for (iter = 1;; ++iter) {
      if (msglvl > 0) {
        int it = iter;
        detail::debug.ivout(1, &it, "_naup2: **** Start of major iteration number ****");
      }

      np = kplusp - nev;
      if (msglvl > 1) {
        detail::debug.ivout(1, &nev, "_naup2: The length of the current Arnoldi factorization");
        detail::debug.ivout(1, &np, "_naup2: Extend the Arnoldi factorization by");
      }

      cnaitr<Scalar, Backend>(bref, bmat, n, nev, np, mode, resid, rnorm, v, ldv, h, ldh, workd, workc, info, op, bop, comm);
      if (info > 0) {
        np     = info;
        mxiter = iter;
        info   = -9999;
        end_cnaup2();
        return;
      }

      if (msglvl > 1) detail::debug.vout(1, &rnorm, "_naup2: Corresponding B-norm of the residual");

      cneigh<Scalar>(rnorm, kplusp, h, ldh, ritz, bounds, q, ldq, workl, rwork, ierr);
      if (ierr != 0) {
        info = -8;
        end_cnaup2();
        return;
      }

      // Stash the unsorted neigh output (debug only, mirrors znaup2).
      detail::Ops<Scalar>::copy(kplusp, ritz, 1, &workl[kplusp * kplusp], 1);
      detail::Ops<Scalar>::copy(kplusp, bounds, 1, &workl[kplusp * kplusp + kplusp], 1);

      nev = nev0;
      np  = np0;
      detail::cngets<Scalar>(ishift, which, nev, np, ritz, bounds);

      detail::cnconv<Scalar>(nev, &ritz[np], &bounds[np], tol, nconv);

      if (msglvl > 2) {
        int kp[3] = {nev, np, nconv};
        detail::debug.ivout(3, kp, "_naup2: NEV, NP, NCONV are");
        detail::debug.vout(kplusp, ritz, "_naup2: The eigenvalues of H");
        detail::debug.vout(kplusp, bounds, "_naup2: Ritz estimates of the current NCV Ritz values");
      }

      {
        int nptemp = np;
        for (int j = 0; j < nptemp; j++) {
          if (bounds[j] == Scalar(0)) {
            np--;
            nev++;
          }
        }
      }

      if (nconv >= nev0 || iter > mxiter || np == 0) {
        if (msglvl > 4) {
          detail::debug.vout(kplusp, &workl[kplusp * kplusp], "_naup2: Eigenvalues computed by _neigh:");
          detail::debug.vout(kplusp, &workl[kplusp * kplusp + kplusp], "_naup2: Ritz estimates computed by _neigh:");
        }

        h[2] = Scalar(rnorm, Real(0));  // stash rnorm in H(3,1) for cneupd

        if (std::strcmp(which, "LM") == 0) std::strcpy(wprime, "SM");
        else if (std::strcmp(which, "SM") == 0) std::strcpy(wprime, "LM");
        else if (std::strcmp(which, "LR") == 0) std::strcpy(wprime, "SR");
        else if (std::strcmp(which, "SR") == 0) std::strcpy(wprime, "LR");
        else if (std::strcmp(which, "LI") == 0) std::strcpy(wprime, "SI");
        else if (std::strcmp(which, "SI") == 0) std::strcpy(wprime, "LI");
        detail::csortc<Scalar>(wprime, true, kplusp, ritz, bounds);

        for (int j = 0; j < nev0; j++) {
          Real rtemp = std::max(eps23, std::abs(ritz[j]));
          bounds[j]  = bounds[j] / rtemp;
        }
        detail::csortc<Scalar>("LM", true, nev0, bounds, ritz);
        for (int j = 0; j < nev0; j++) {
          Real rtemp = std::max(eps23, std::abs(ritz[j]));
          bounds[j]  = bounds[j] * rtemp;
        }
        detail::csortc<Scalar>(which, true, nconv, ritz, bounds);

        if (msglvl > 1) {
          detail::debug.vout(kplusp, ritz, "_naup2: Sorted eigenvalues");
          detail::debug.vout(kplusp, bounds, "_naup2: Sorted ritz estimates.");
        }

        if (iter > mxiter && nconv < nev0) info = 1;
        if (np == 0 && nconv < nev0) info = 2;

        np     = nconv;
        mxiter = iter;
        nev    = nconv;
        end_cnaup2();
        return;

      } else if (nconv < nev0 && ishift == 1) {
        int nevbef = nev;
        nev        = nev + std::min(nconv, np / 2);
        if (nev == 1 && kplusp >= 6)
          nev = kplusp / 2;
        else if (nev == 1 && kplusp > 3)
          nev = 2;
        np = kplusp - nev;
        if (nevbef < nev) detail::cngets<Scalar>(ishift, which, nev, np, ritz, bounds);
      }

      if (msglvl > 0) {
        detail::debug.ivout(1, &nconv, "_naup2: no. of \"converged\" Ritz values at this iter.");
        if (msglvl > 1) {
          int kp[2] = {nev, np};
          detail::debug.ivout(2, kp, "_naup2: NEV and NP are");
          detail::debug.vout(nev, &ritz[np], "_naup2: \"wanted\" Ritz values ");
          detail::debug.vout(nev, &bounds[np], "_naup2: Ritz estimates of the \"wanted\" values ");
        }
      }

      detail::cnapps<Scalar, Backend>(bref, n, nev, np, ritz, v, ldv, h, ldh, resid, q, ldq, rwork, workd);

      // B-norm of the residual for the compressed factorization.
      detail::arscnd(t2);
      if (bmat[0] == 'G') {
        detail::stats.nbx++;
        detail::Ops<Scalar, Backend>::copy(bref, n, resid, 1, &workd[n], 1);
        bop(&workd[n], workd);
        rnorm = std::sqrt(std::abs(detail::prdotc<Scalar, Backend>(bref, comm, n, resid, 1, workd, 1)));
      } else {
        detail::Ops<Scalar, Backend>::copy(bref, n, resid, 1, workd, 1);
        rnorm = detail::pnrm2<Scalar, Backend>(bref, comm, n, resid, 1);
      }
      if (bmat[0] == 'G') {
        detail::arscnd(t3);
        detail::stats.mvbx += (t3 - t2);
      }

      if (msglvl > 2) {
        detail::debug.vout(1, &rnorm, "_naup2: B-norm of residual for compressed factorization");
        detail::debug.mout(nev, nev, h, ldh, "_naup2: Compressed upper Hessenberg matrix H");
      }
    }  // unreachable: the loop exits only through the convergence-exit return
  }

  // cnaupd — complex non-Hermitian eigensolver entry point (callback version,
  // port of ARPACK znaupd). Modes 1 (standard), 2 (generalized regular
  // inverse), 3 (complex shift-invert). workl is complex (length
  // 3*ncv^2 + 5*ncv); rwork is real (length ncv).
  template <typename Scalar, typename Backend = detail::CpuBackend, typename OP, typename BOP, typename Comm>
  void cnaupd(detail::BackendRef<Backend> bref, const char* bmat, int n, const char* which, int nev,
              detail::real_t<Scalar>& tol, Scalar* resid, int ncv, Scalar* v, int ldv, int* iparam, int* ipntr, Scalar* workd,
              Scalar* workc, Scalar* workl, int lworkl, detail::real_t<Scalar>* rwork, int& info, OP&& op, BOP&& bop,
              const Comm& comm) {
    using Real = detail::real_t<Scalar>;
    detail::stats.reset();
    double t0, t1;
    detail::arscnd(t0);
    int msglvl = detail::debug.aupd;

    int ishift = iparam[0];
    int mxiter = iparam[2];
    int iupd   = 1;
    int mode   = iparam[6];
    int ierr   = 0;

    if (n <= 0)
      ierr = -1;
    else if (nev <= 0)
      ierr = -2;
    else if (ncv <= nev + 1 || ncv > n)
      ierr = -3;
    else if (mxiter <= 0)
      ierr = -4;
    else if (std::strcmp(which, "LM") != 0 && std::strcmp(which, "SM") != 0 && std::strcmp(which, "LR") != 0 &&
             std::strcmp(which, "SR") != 0 && std::strcmp(which, "LI") != 0 && std::strcmp(which, "SI") != 0)
      ierr = -5;
    else if (bmat[0] != 'I' && bmat[0] != 'G')
      ierr = -6;
    else if (lworkl < 3 * ncv * ncv + 5 * ncv)
      ierr = -7;
    else if (mode < 1 || mode > 3)
      ierr = -10;
    else if (mode == 1 && bmat[0] == 'G')
      ierr = -11;
    else if (ishift < 0 || ishift > 1)
      ierr = -12;

    if (ierr != 0) {
      info = ierr;
      return;
    }

    if (tol <= Real(0)) tol = detail::Ops<Scalar>::lamch("EpsMach");

    int np   = ncv - nev;
    int nev0 = nev;

    for (int j = 0; j < 3 * ncv * ncv + 5 * ncv; j++) workl[j] = Scalar(0);

    int ldh    = ncv;
    int ldq    = ncv;
    int ih     = 0;
    int ritz   = ih + ldh * ncv;
    int bounds = ritz + ncv;
    int iq     = bounds + ncv;
    int iw     = iq + ldq * ncv;
    int next   = iw + ncv * ncv + 3 * ncv;

    ipntr[3]   = next;
    ipntr[4]   = ih;
    ipntr[5]   = ritz;
    ipntr[6]   = iq;
    ipntr[7]   = bounds;
    ipntr[13]  = iw;

    cnaup2<Scalar, Backend>(bref, bmat, n, which, nev0, np, tol, resid, mode, iupd, ishift, mxiter, v, ldv, &workl[ih], ldh,
                            &workl[ritz], &workl[bounds], &workl[iq], ldq, &workl[iw], rwork, workd, workc, info, op, bop, comm);

    iparam[2]  = mxiter;
    iparam[4]  = np;
    iparam[8]  = detail::stats.nopx;
    iparam[9]  = detail::stats.nbx;
    iparam[10] = detail::stats.nrorth;

    if (info == 2) info = 3;

    detail::arscnd(t1);
    detail::stats.aupd = t1 - t0;
    if (msglvl > 0) {
      detail::debug.ivout(1, &mxiter, "_naupd: Number of update iterations taken");
      detail::debug.ivout(1, &np, "_naupd: Number of \"converged\" Ritz values");
    }
  }

  // cnaupd no-BackendRef overload — defaults to CpuBackend (tests, examples).
  template <typename Scalar, typename OP, typename BOP, typename Comm>
  void cnaupd(const char* bmat, int n, const char* which, int nev, detail::real_t<Scalar>& tol, Scalar* resid, int ncv,
              Scalar* v, int ldv, int* iparam, int* ipntr, Scalar* workd, Scalar* workc, Scalar* workl, int lworkl,
              detail::real_t<Scalar>* rwork, int& info, OP&& op, BOP&& bop, const Comm& comm) {
    cnaupd<Scalar, detail::CpuBackend>(detail::BackendRef<detail::CpuBackend>{}, bmat, n, which, nev, tol, resid, ncv, v, ldv,
                                       iparam, ipntr, workd, workc, workl, lworkl, rwork, info, std::forward<OP>(op),
                                       std::forward<BOP>(bop), comm);
  }

  // cneupd — post-process a converged cnaupd run into eigenvalues d (and, if
  // rvec, eigenvectors z) (port of ARPACK zneupd). Complex non-Hermitian, so
  // it is CPU-only and works entirely on the host workspace: an upper-
  // triangular Schur factor (no real-Schur 2x2 blocks) and no conjugate-pair
  // bookkeeping make it markedly simpler than the real neupd.
  //
  // d : nev complex eigenvalues (REGULR -> Ritz values; SHIFTI -> 1/theta+sigma)
  // z : n x nev complex eigenvectors (column-major) when rvec.
  // workev : complex scratch, length 2*ncv ; rwork : real scratch, length ncv.
  template <typename Scalar>
  void cneupd(bool rvec, const char* howmny, Scalar* d, Scalar* z, int ldz, Scalar sigma, Scalar* workev, const char* bmat,
              int n, const char* which, int nev, detail::real_t<Scalar> tol, Scalar* resid, int ncv, Scalar* v, int ldv,
              int* iparam, int* ipntr, Scalar* workd, Scalar* workl, int lworkl, detail::real_t<Scalar>* rwork, int& info) {
    using Real = detail::real_t<Scalar>;
    int  msglvl = detail::debug.eupd;
    int  mode   = iparam[6];
    int  nconv  = iparam[4];
    info        = 0;

    Real eps23  = detail::Ops<Scalar>::lamch("Epsilon-Machine");
    eps23       = std::pow(eps23, Real(2.0 / 3.0));

    int ierr = 0;
    if (nconv <= 0)
      ierr = -14;
    else if (n <= 0)
      ierr = -1;
    else if (nev <= 0)
      ierr = -2;
    else if (ncv <= nev + 1 || ncv > n)
      ierr = -3;
    else if (std::strcmp(which, "LM") != 0 && std::strcmp(which, "SM") != 0 && std::strcmp(which, "LR") != 0 &&
             std::strcmp(which, "SR") != 0 && std::strcmp(which, "LI") != 0 && std::strcmp(which, "SI") != 0)
      ierr = -5;
    else if (bmat[0] != 'I' && bmat[0] != 'G')
      ierr = -6;
    else if (lworkl < 3 * ncv * ncv + 4 * ncv)
      ierr = -7;
    else if (rvec && howmny[0] != 'A' && howmny[0] != 'P' && howmny[0] != 'S')
      ierr = -13;
    else if (howmny[0] == 'S')
      ierr = -12;

    char type[7];
    if (mode == 1 || mode == 2)
      std::strcpy(type, "REGULR");
    else if (mode == 3)
      std::strcpy(type, "SHIFTI");
    else
      ierr = -10;
    if (mode == 1 && bmat[0] == 'G') ierr = -11;

    if (ierr != 0) {
      info = ierr;
      return;
    }

    int ih     = ipntr[4];
    int ritz   = ipntr[5];
    int bounds = ipntr[7];
    int ldh    = ncv;
    int ldq    = ncv;
    int iheig  = bounds + ldh;
    int ihbds  = iheig + ldh;
    int iuptri = ihbds + ldh;
    int invsub = iuptri + ldh * ncv;
    ipntr[8]   = iheig;
    ipntr[10]  = ihbds;
    ipntr[11]  = iuptri;
    ipntr[12]  = invsub;

    int    irz = ipntr[13] + ncv * ncv;
    int    ibd = irz + ncv;

    Scalar rnorm  = workl[ih + 2];
    workl[ih + 2] = Scalar(0);

    if (msglvl > 2) {
      detail::debug.vout(ncv, &workl[irz], "_neupd: Ritz values passed in from _NAUPD.");
      detail::debug.vout(ncv, &workl[ibd], "_neupd: Ritz estimates passed in from _NAUPD.");
    }

    std::vector<int> select(ncv, 0);

    if (rvec) {
      bool reord = false;
      for (int j = 0; j < ncv; j++) {
        workl[bounds + j] = Scalar(Real(j + 1), Real(0));
        select[j]         = 0;
      }

      {
        int np = ncv - nev, nev_t = nev;
        detail::cngets<Scalar>(/*ishift=*/0, which, nev_t, np, &workl[irz], &workl[bounds]);
      }

      int numcnv = 0;
      for (int j = 1; j <= ncv; j++) {
        Real rtemp = std::max(eps23, std::abs(workl[irz + ncv - j]));
        int  jj    = static_cast<int>(std::real(workl[bounds + ncv - j]));
        if (numcnv < nconv && std::abs(workl[ibd + jj - 1]) <= tol * rtemp) {
          select[jj - 1] = 1;
          numcnv++;
          if (jj > nconv) reord = true;
        }
      }

      if (numcnv != nconv) {
        info = -15;
        return;
      }

      detail::Ops<Scalar>::copy(ldh * ncv, &workl[ih], 1, &workl[iuptri], 1);
      {
        Scalar czero = Scalar(0), cone = Scalar(1);
        detail::Ops<Scalar>::laset_("All", &ncv, &ncv, &czero, &cone, &workl[invsub], &ldq);
      }
      {
        int wantt = 1, wantz = 1, ilo = 1;
        detail::Ops<Scalar>::lahqr_cmplx(&wantt, &wantz, &ncv, &ilo, &ncv, &workl[iuptri], &ldh, &workl[iheig], &ilo, &ncv,
                                         &workl[invsub], &ldq, &ierr);
      }
      detail::Ops<Scalar>::copy(ncv, &workl[invsub + ncv - 1], ldq, &workl[ihbds], 1);
      if (ierr != 0) {
        info = -8;
        return;
      }

      if (reord) {
        int    nconv2;
        Real   conds, sep;
        int    lwork_val = ncv;
        detail::Ops<Scalar>::trsen_cmplx("None", "V", select.data(), &ncv, &workl[iuptri], &ldh, &workl[invsub], &ldq,
                                         &workl[iheig], &nconv2, &conds, &sep, workev, &lwork_val, &ierr);
        if (nconv2 < nconv) nconv = nconv2;
        if (ierr == 1) {
          info = 1;
          return;
        }
      }

      detail::Ops<Scalar>::copy(ncv, &workl[invsub + ncv - 1], ldq, &workl[ihbds], 1);

      if (std::strcmp(type, "REGULR") == 0) detail::Ops<Scalar>::copy(nconv, &workl[iheig], 1, d, 1);

      detail::Ops<Scalar>::geqr2_(&ncv, &nconv, &workl[invsub], &ldq, workev, &workev[ncv], &ierr);
      detail::Ops<Scalar>::orm2r_("Right", "Notranspose", &n, &ncv, &nconv, &workl[invsub], &ldq, workev, v, &ldv, &workd[n],
                                  &ierr);
      detail::Ops<Scalar>::lacpy("All", n, nconv, v, ldv, z, ldz);

      for (int j = 0; j < nconv; j++) {
        if (std::real(workl[invsub + j * ldq + j]) < Real(0)) {
          detail::Ops<Scalar>::scal(nconv, Scalar(-1), &workl[iuptri + j], ldq);
          detail::Ops<Scalar>::scal(nconv, Scalar(-1), &workl[iuptri + j * ldq], 1);
        }
      }

      if (howmny[0] == 'A') {
        for (int j = 0; j < ncv; j++) select[j] = (j < nconv) ? 1 : 0;

        {
          Scalar vl_dummy{};
          int    ldvl = 1, outncv = 0;
          detail::Ops<Scalar>::trevc_cmplx("Right", "Select", select.data(), &ncv, &workl[iuptri], &ldq, &vl_dummy, &ldvl,
                                           &workl[invsub], &ldq, &ncv, &outncv, workev, rwork, &ierr);
        }
        if (ierr != 0) {
          info = -9;
          return;
        }

        for (int j = 0; j < nconv; j++) {
          Real rtemp = Real(1) / detail::Ops<Scalar>::nrm2(ncv, &workl[invsub + j * ldq], 1);
          detail::Ops<Scalar>::rscal(ncv, rtemp, &workl[invsub + j * ldq], 1);
          workev[j] = detail::Ops<Scalar>::dotc(j + 1, &workl[ihbds], 1, &workl[invsub + j * ldq], 1);
        }

        detail::Ops<Scalar>::copy(nconv, workev, 1, &workl[ihbds], 1);

        detail::Ops<Scalar>::geqr2_(&ncv, &nconv, &workl[invsub], &ldq, workev, &workev[ncv], &ierr);
        detail::Ops<Scalar>::orm2r_("Right", "Notranspose", &n, &ncv, &nconv, &workl[invsub], &ldq, workev, z, &ldz, &workd[n],
                                    &ierr);
        {
          Scalar cone = Scalar(1);
          detail::Ops<Scalar>::trmm_("Right", "Upper", "No transpose", "Non-unit", &n, &nconv, &cone, &workl[invsub], &ldq, z,
                                     &ldz);
        }
      }

    } else {
      detail::Ops<Scalar>::copy(nconv, &workl[ritz], 1, d, 1);
      detail::Ops<Scalar>::copy(nconv, &workl[ritz], 1, &workl[iheig], 1);
      detail::Ops<Scalar>::copy(nconv, &workl[bounds], 1, &workl[ihbds], 1);
    }

    if (std::strcmp(type, "REGULR") == 0) {
      if (rvec) detail::Ops<Scalar>::scal(ncv, rnorm, &workl[ihbds], 1);
    } else {  // SHIFTI
      if (rvec) detail::Ops<Scalar>::scal(ncv, rnorm, &workl[ihbds], 1);
      for (int k = 0; k < ncv; k++) {
        Scalar temp      = workl[iheig + k];
        workl[ihbds + k] = workl[ihbds + k] / temp / temp;
      }
      for (int k = 0; k < nconv; k++) d[k] = Scalar(1) / workl[iheig + k] + sigma;
    }

    if (std::strcmp(type, "REGULR") != 0 && msglvl > 1) {
      detail::debug.vout(nconv, d, "_neupd: Untransformed Ritz values.");
      detail::debug.vout(nconv, &workl[ihbds], "_neupd: Ritz estimates of the untransformed Ritz values.");
    } else if (msglvl > 1) {
      detail::debug.vout(nconv, d, "_neupd: Converged Ritz values.");
      detail::debug.vout(nconv, &workl[ihbds], "_neupd: Associated Ritz estimates.");
    }

    if (rvec && howmny[0] == 'A' && std::strcmp(type, "SHIFTI") == 0) {
      for (int j = 0; j < nconv; j++) {
        if (workl[iheig + j] != Scalar(0)) workev[j] = workl[invsub + j * ldq + ncv - 1] / workl[iheig + j];
      }
      detail::Ops<Scalar>::geru(n, nconv, Scalar(1), resid, 1, workev, 1, z, ldz);
    }
  }

}  // namespace arnoldi::detail

#endif  // ARNOLDI_DETAIL_CNONSYM_HPP
