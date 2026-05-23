#ifndef ARNOLDI_ARNOLDI_HPP
#define ARNOLDI_ARNOLDI_HPP

// Arnoldi<K, Scalar> — callback-style ARPACK driver class.
//
//   Kind::Sym    + real Scalar          → dsaupd/dseupd, ssaupd/sseupd
//   Kind::Nonsym + real Scalar          → dnaupd/dneupd, snaupd/sneupd
//                                         (complex eigenvalues returned as
//                                          conjugate pairs in two real arrays)
//   Kind::Nonsym + std::complex<Real>   → znaupd/zneupd, cnaupd/cneupd
//                                         (complex non-Hermitian; eigenvalues
//                                          as one complex array — CpuBackend only)
//   Kind::Herm   + std::complex<Real>   → Hermitian via saupd<complex<Real>>
//
// Usage:
//   arnoldi::Arnoldi<arnoldi::Kind::Sym, double> s("I", n, "LM", nev, ncv);
//   s.tol(1e-10).maxiter(500);
//   s.solve([&](const double* x, double* y) { /* y = A*x */ });
//   auto r = s.eigenpairs();          // r.values, r.vectors
//
// See examples/ for one demo per Kind.

#include <arnoldi/comm.hpp>
#include <arnoldi/detail.hpp>
#include <array>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace arnoldi {

  enum class Kind { Sym, Nonsym, Herm };

  namespace detail {

    template <class T>
    struct is_complex : std::false_type {};
    template <class T>
    struct is_complex<std::complex<T>> : std::true_type {};

    template <class T>
    struct real_of {
      using type = T;
    };
    template <class T>
    struct real_of<std::complex<T>> {
      using type = T;
    };

    template <class T>
    inline constexpr bool is_complex_v = is_complex<T>::value;

    // Per-solver-kind workspace. Owns every buffer whose size or scalar type
    // depends on (Kind, Scalar, Backend), so the Arnoldi class is freed from a
    // thicket of `if constexpr` member declarations. The length-n / Krylov
    // buffers (resid, v, workd, workc) live on the backend and are
    // device-resident under a device backend; the small Hessenberg / Ritz
    // bookkeeping (workl, workev, rwork) is always host-resident.
    //
    // The complex non-Hermitian path is the only kind whose projected matrix
    // is complex, so it is the only one with a complex `workl` / `workev` and
    // a separate real `rwork`. Every other kind reduces to a real Hessenberg
    // (nonsym) or real tridiagonal (sym / Hermitian).
    template <Kind K, typename Scalar, typename Backend>
    struct Workspace {
      using real_type = typename real_of<Scalar>::type;

      static constexpr bool is_nonsym  = (K == Kind::Nonsym);
      static constexpr bool is_cnonsym = is_nonsym && is_complex_v<Scalar>;

      // workl / workev scalar type: complex only for the complex non-Hermitian
      // path; real for everything else.
      using book_type = std::conditional_t<is_cnonsym, Scalar, real_type>;

      template <typename T>
      using device_buffer = typename arnoldi::detail::buffer_traits<Backend, T>::vector_type;

      device_buffer<Scalar>  resid, v, workd, workc;
      std::vector<book_type> workl, workev;
      std::vector<real_type> rwork;
      int                    lworkl = 0;

      void allocate(int n, int ncv, int ldv) {
        resid.assign(static_cast<std::size_t>(n), Scalar{});
        v.assign(static_cast<std::size_t>(ldv) * ncv, Scalar{});
        workd.assign(static_cast<std::size_t>(3 * n), Scalar{});
        workc.assign(static_cast<std::size_t>(ncv), Scalar{});

        if constexpr (is_cnonsym) {
          lworkl = 3 * ncv * ncv + 5 * ncv;
          workev.assign(static_cast<std::size_t>(2 * ncv), book_type{});
          rwork.assign(static_cast<std::size_t>(ncv), real_type{});
        } else if constexpr (is_nonsym) {
          lworkl = 3 * ncv * ncv + 6 * ncv;
          workev.assign(static_cast<std::size_t>(3 * ncv), book_type{});
        } else {  // Sym / Herm — real tridiagonal projected matrix
          lworkl = ncv * ncv + 8 * ncv;
        }
        workl.assign(static_cast<std::size_t>(lworkl), book_type{});
      }
    };

  }  // namespace detail

  template <Kind K, typename Scalar, typename Comm = SerialComm, typename Backend = arnoldi::detail::CpuBackend>
  class Arnoldi {
  public:
    using real_type   = typename detail::real_of<Scalar>::type;
    using scalar_type = Scalar;
    using backend_type = Backend;

  private:
    static_assert(std::is_floating_point_v<real_type>,
                  "Scalar must be float, double, std::complex<float>, or std::complex<double>");

    static_assert(K != Kind::Sym || !detail::is_complex_v<Scalar>,
                  "Kind::Sym requires a real Scalar (use Kind::Herm for complex Hermitian)");

    // Kind::Nonsym accepts either a real Scalar (dnaupd/snaupd) or a complex
    // Scalar (znaupd/cnaupd — the complex non-Hermitian path).

    static_assert(K != Kind::Herm || detail::is_complex_v<Scalar>,
                  "Kind::Herm requires a complex Scalar (std::complex<float/double>)");

    // The nonsymmetric path goes through real-Schur LAPACK auxiliaries
    // (dlahqr_/dtrsen_/dtrevc_) that have no cuSOLVER analogue for
    // Hessenberg matrices. Only Sym / Herm are supported under device
    // backends; reject Nonsym + non-CpuBackend at compile time.
    static_assert(K != Kind::Nonsym || std::is_same_v<Backend, arnoldi::detail::CpuBackend>,
                  "Kind::Nonsym requires CpuBackend (no device specialization for the real-Schur LAPACK aux)");

  public:
    Arnoldi(std::string bmat, int n, std::string which, int nev, int ncv, Comm comm = Comm{}, Backend backend = Backend{}) :
        bmat_(std::move(bmat)), which_(std::move(which)), n_(n), nev_(nev), ncv_(ncv), ldv_(n), comm_(std::move(comm)),
        backend_(std::move(backend)) {
      if (n_ <= 0) throw std::invalid_argument("Arnoldi: n must be > 0");
      if (nev_ <= 0) throw std::invalid_argument("Arnoldi: nev must be > 0");
      int n_global = comm_.allreduce_sum(n_);
      if (ncv_ > n_global) throw std::invalid_argument("Arnoldi: ncv must be <= global dimension N");
      if (bmat_ != "I" && bmat_ != "G") throw std::invalid_argument("Arnoldi: bmat must be \"I\" or \"G\"");
      if constexpr (K == Kind::Nonsym) {
        if (which_ != "LM" && which_ != "SM" && which_ != "LR" && which_ != "SR" && which_ != "LI" && which_ != "SI")
          throw std::invalid_argument("Arnoldi<Nonsym>: which must be one of LM, SM, LR, SR, LI, SI");
      } else {
        if (which_ != "LM" && which_ != "SM" && which_ != "LA" && which_ != "SA" && which_ != "BE")
          throw std::invalid_argument("Arnoldi<Sym/Herm>: which must be one of LM, SM, LA, SA, BE");
      }

      if constexpr (K == Kind::Nonsym) {
        if (ncv_ <= nev_ + 1) throw std::invalid_argument("Arnoldi<Nonsym>: ncv must satisfy ncv > nev+1");
      } else {
        if (ncv_ <= nev_) throw std::invalid_argument("Arnoldi<Sym/Herm>: ncv must satisfy ncv > nev");
      }

      ws_.allocate(n_, ncv_, ldv_);

      iparam_[0] = 1;
      iparam_[2] = 300;
      iparam_[6] = 1;
    }

    Arnoldi& tol(real_type t) noexcept {
      tol_ = t;
      return *this;
    }
    Arnoldi& maxiter(int m) noexcept {
      iparam_[2] = m;
      return *this;
    }
    Arnoldi& mode(int m) noexcept {
      iparam_[6] = m;
      return *this;
    }
    Arnoldi& ishift(int s) noexcept {
      iparam_[0] = s;
      return *this;
    }

    // Seed the iteration with a user-provided initial residual vector. `r`
    // is a HOST pointer; under CudaBackend the data is staged H->D once,
    // here, into the device-resident resid_ buffer.
    Arnoldi& initial_resid(const Scalar* r) {
      arnoldi::detail::buffer_traits<Backend, scalar_type>::copy_from_host(ws_.resid, r, static_cast<std::size_t>(n_));
      info_in_ = 1;
      return *this;
    }

    // Device-pointer overload: only available under a non-CpuBackend (e.g.
    // CudaBackend). Copies device-to-device into resid_. The device-specific
    // buffer_traits specialization supplies copy_from_device; this member
    // is SFINAE'd out under CpuBackend.
    template <typename B = Backend, std::enable_if_t<!std::is_same_v<B, arnoldi::detail::CpuBackend>, int> = 0>
    Arnoldi& initial_resid_device(const Scalar* r) {
      arnoldi::detail::buffer_traits<B, scalar_type>::copy_from_device(ws_.resid, r, static_cast<std::size_t>(n_));
      info_in_ = 1;
      return *this;
    }

    // Accessor returning a reference to the owned backend. Users invoking
    // a GPU matvec from inside their callback can grab the cuBLAS handle
    // and stream via `solver.backend().handle()` / `solver.backend().stream()`.
    Backend&       backend() noexcept { return backend_; }
    const Backend& backend() const noexcept { return backend_; }

    template <class Op>
    void solve(Op&& op) {
      info_ = info_in_;
      dispatch_aupd_(std::forward<Op>(op));
    }

    template <class Op, class Bop>
    void solve(Op&& op, Bop&& bop) {
      info_ = info_in_;
      dispatch_aupd_(std::forward<Op>(op), std::forward<Bop>(bop));
    }

    struct SymResult {
      std::vector<real_type>   values;   // size nev
      std::vector<scalar_type> vectors;  // n × nev (column-major), empty if !rvec
    };
    struct NonsymResult {
      // Eigenvalues come as (re, im); conjugate pairs occupy two adjacent slots.
      std::vector<real_type>   values_re;  // size nev+1
      std::vector<real_type>   values_im;  // size nev+1
      // Eigenvectors: real Schur basis in ldv × (nev+1).  For a conjugate
      // pair (values_im[i] != 0), columns i and i+1 hold Re and Im parts.
      std::vector<scalar_type> vectors;
    };
    struct HermResult {
      std::vector<real_type>   values;   // size nev (Hermitian → real)
      std::vector<scalar_type> vectors;  // n × nev complex
    };
    // Complex non-Hermitian: eigenvalues are genuinely complex (no re/im split,
    // no conjugate-pair padding), so the result is one complex array of size
    // nev plus an n × nev complex eigenvector matrix.
    struct ComplexNonsymResult {
      std::vector<scalar_type> values;   // size nev
      std::vector<scalar_type> vectors;  // n × nev (column-major), empty if !rvec
    };

    static constexpr bool is_complex_nonsym = (K == Kind::Nonsym) && detail::is_complex_v<Scalar>;

    using Result = std::conditional_t<
        K == Kind::Sym, SymResult,
        std::conditional_t<K == Kind::Herm, HermResult,
                           std::conditional_t<is_complex_nonsym, ComplexNonsymResult, NonsymResult>>>;

    // Sym / Herm result with eigenvectors left on the device. Eigenvalues are
    // always host-resident (they come out of the ncv-sized Hessenberg
    // subproblem, computed on host). The eigenvector matrix is the device
    // buffer seupd's final GEMM wrote into — handed back without the n×nev
    // device→host copy that eigenpairs() performs.
    struct DeviceResult {
      std::vector<real_type>                                                    values;   // size nev (host)
      typename arnoldi::detail::buffer_traits<Backend, scalar_type>::vector_type vectors;  // n × nev (device)
    };

    // Real shift (Sym / Herm only).
    template <Kind KK = K, std::enable_if_t<KK != Kind::Nonsym, int> = 0>
    Result eigenpairs(bool compute_vectors = true, real_type sigma = real_type{}) {
      return extract_(compute_vectors, sigma);
    }

    // Real nonsymmetric overload: separate real/imag parts of the shift.
    template <Kind KK = K, std::enable_if_t<KK == Kind::Nonsym && !detail::is_complex_v<Scalar>, int> = 0>
    Result eigenpairs(bool compute_vectors = true, real_type sigmar = real_type{}, real_type sigmai = real_type{}) {
      return extract_(compute_vectors, sigmar, sigmai);
    }

    // Complex non-Hermitian overload: a single complex shift.
    template <Kind KK = K, std::enable_if_t<KK == Kind::Nonsym && detail::is_complex_v<Scalar>, int> = 0>
    Result eigenpairs(bool compute_vectors = true, scalar_type sigma = scalar_type{}) {
      return extract_cnonsym_(compute_vectors, sigma);
    }

    // Sym / Herm only, device backends only: extract eigenpairs leaving the
    // eigenvector matrix on the device (column-major, n × nev). Use this when
    // downstream work consumes the eigenvectors on the GPU and the host copy
    // that eigenpairs() does would be wasted.
    template <Kind KK = K, typename B = Backend,
              std::enable_if_t<KK != Kind::Nonsym && !std::is_same_v<B, arnoldi::detail::CpuBackend>, int> = 0>
    DeviceResult eigenpairs_device(bool compute_vectors = true, real_type sigma = real_type{}) {
      DeviceResult out{};
      out.values.assign(static_cast<std::size_t>(nev_), real_type{});
      if (compute_vectors) out.vectors.assign(static_cast<std::size_t>(n_) * nev_, Scalar{});

      auto bref = backend_.ref();
      arnoldi::detail::seupd<Scalar, Backend>(bref, compute_vectors, "A", out.values.data(),
                                              compute_vectors ? out.vectors.data() : nullptr, n_, sigma, bmat_.c_str(), n_,
                                              which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_, ws_.v.data(), ldv_,
                                              iparam_.data(), ipntr_.data(), ws_.workd.data(), ws_.workl.data(), ws_.lworkl,
                                              info_, comm_);
      return out;
    }

    bool             converged() const noexcept { return info_ == 0 && iparam_[4] >= nev_; }
    int              num_converged() const noexcept { return iparam_[4]; }
    int              num_iterations() const noexcept { return iparam_[2]; }
    int              num_op_applies() const noexcept { return iparam_[8]; }
    int              info() const noexcept { return info_; }

    // workl is real for sym/Herm/real-nonsym and complex for the complex
    // non-Hermitian path; the accessor reports whichever the workspace holds.
    using workl_type = typename detail::Workspace<K, scalar_type, Backend>::book_type;

    const Scalar*     v() const noexcept { return ws_.v.data(); }
    Scalar*           workd() noexcept { return ws_.workd.data(); }
    const workl_type* workl() const noexcept { return ws_.workl.data(); }
    const int*        iparam() const noexcept { return iparam_.data(); }
    const int*        ipntr() const noexcept { return ipntr_.data(); }

  private:
    template <class Op, class Bop>
    void dispatch_aupd_(Op&& op, Bop&& bop) {
      auto bref = backend_.ref();
      if constexpr (is_complex_nonsym) {
        arnoldi::detail::cnaupd<scalar_type, Backend>(bref, bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(),
                                                      ncv_, ws_.v.data(), ldv_, iparam_.data(), ipntr_.data(), ws_.workd.data(),
                                                      ws_.workc.data(), ws_.workl.data(), ws_.lworkl, ws_.rwork.data(), info_,
                                                      std::forward<Op>(op), std::forward<Bop>(bop), comm_);
      } else if constexpr (K == Kind::Nonsym) {
        arnoldi::detail::naupd<real_type, Backend>(bref, bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_,
                                                   ws_.v.data(), ldv_, iparam_.data(), ipntr_.data(), ws_.workd.data(),
                                                   ws_.workc.data(), ws_.workl.data(), ws_.lworkl, info_, std::forward<Op>(op),
                                                   std::forward<Bop>(bop), comm_);
      } else {  // Sym or Herm
        arnoldi::detail::saupd<Scalar, Backend>(bref, bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_,
                                                ws_.v.data(), ldv_, iparam_.data(), ipntr_.data(), ws_.workd.data(),
                                                ws_.workc.data(), ws_.workl.data(), ws_.lworkl, info_, std::forward<Op>(op),
                                                std::forward<Bop>(bop), comm_);
      }
    }

    template <class Op>
    void dispatch_aupd_(Op&& op) {
      auto bref = backend_.ref();
      if constexpr (is_complex_nonsym) {
        arnoldi::detail::cnaupd<scalar_type, Backend>(
            bref, bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_, ws_.v.data(), ldv_, iparam_.data(),
            ipntr_.data(), ws_.workd.data(), ws_.workc.data(), ws_.workl.data(), ws_.lworkl, ws_.rwork.data(), info_,
            std::forward<Op>(op), [](const Scalar*, Scalar*) {}, comm_);
      } else if constexpr (K == Kind::Nonsym) {
        arnoldi::detail::naupd<real_type, Backend>(
            bref, bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_, ws_.v.data(), ldv_, iparam_.data(),
            ipntr_.data(), ws_.workd.data(), ws_.workc.data(), ws_.workl.data(), ws_.lworkl, info_, std::forward<Op>(op),
            [](const real_type*, real_type*) {}, comm_);
      } else {
        arnoldi::detail::saupd<Scalar, Backend>(
            bref, bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_, ws_.v.data(), ldv_, iparam_.data(),
            ipntr_.data(), ws_.workd.data(), ws_.workc.data(), ws_.workl.data(), ws_.lworkl, info_, std::forward<Op>(op),
            [](const Scalar*, Scalar*) {}, comm_);
      }
    }

    Result extract_(bool rvec, real_type sigma) {
      Result out{};
      out.values.assign(static_cast<std::size_t>(nev_), real_type{});
      if (rvec) out.vectors.assign(static_cast<std::size_t>(n_) * nev_, Scalar{});

      auto bref = backend_.ref();
      if constexpr (std::is_same_v<Backend, arnoldi::detail::CpuBackend>) {
        // CPU: seupd writes the final V*S directly into host out.vectors.
        arnoldi::detail::seupd<Scalar, Backend>(bref, rvec, "A", out.values.data(), rvec ? out.vectors.data() : nullptr, n_, sigma,
                                                bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_,
                                                ws_.v.data(), ldv_, iparam_.data(), ipntr_.data(), ws_.workd.data(),
                                                ws_.workl.data(), ws_.lworkl, info_, comm_);
      } else {
        // Device: allocate a device buffer for z, run seupd into it (final
        // GEMM lands on device), then copy down to host out.vectors. The
        // matching `buffer_copy_to_host` and `buffer_traits` specialisations
        // come from the device-specific backend header (e.g. cuda.hpp).
        typename arnoldi::detail::buffer_traits<Backend, scalar_type>::vector_type z_dev;
        if (rvec) z_dev.assign(static_cast<std::size_t>(n_) * nev_, Scalar{});
        arnoldi::detail::seupd<Scalar, Backend>(bref, rvec, "A", out.values.data(), rvec ? z_dev.data() : nullptr, n_, sigma,
                                                bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_,
                                                ws_.v.data(), ldv_, iparam_.data(), ipntr_.data(), ws_.workd.data(),
                                                ws_.workl.data(), ws_.lworkl, info_, comm_);
        if (rvec)
          arnoldi::detail::buffer_traits<Backend, scalar_type>::copy_to_host(out.vectors.data(), z_dev,
                                                                              static_cast<std::size_t>(n_) * nev_);
      }
      return out;
    }

    Result extract_(bool rvec, real_type sigmar, real_type sigmai) {
      Result out{};
      // dnaupd returns up to nev+1 eigenvalue slots (for the possible extra
      // conjugate pair partner); eigenvector matrix matches width.
      out.values_re.assign(static_cast<std::size_t>(nev_ + 1), real_type{});
      out.values_im.assign(static_cast<std::size_t>(nev_ + 1), real_type{});
      if (rvec) out.vectors.assign(static_cast<std::size_t>(n_) * (nev_ + 1), Scalar{});

      auto bref = backend_.ref();
      arnoldi::detail::neupd<real_type, Backend>(bref, rvec, "A", out.values_re.data(), out.values_im.data(),
                                                 rvec ? out.vectors.data() : nullptr, n_, sigmar, sigmai, ws_.workev.data(),
                                                 bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(), ncv_,
                                                 ws_.v.data(), ldv_, iparam_.data(), ipntr_.data(), ws_.workd.data(),
                                                 ws_.workl.data(), ws_.lworkl, info_);
      return out;
    }

    // Complex non-Hermitian extraction (CpuBackend only — enforced by the
    // Nonsym static_assert). All buffers are host-resident.
    Result extract_cnonsym_(bool rvec, scalar_type sigma) {
      Result out{};
      out.values.assign(static_cast<std::size_t>(nev_), scalar_type{});
      if (rvec) out.vectors.assign(static_cast<std::size_t>(n_) * nev_, scalar_type{});

      arnoldi::detail::cneupd<scalar_type>(rvec, "A", out.values.data(), rvec ? out.vectors.data() : nullptr, n_, sigma,
                                           ws_.workev.data(), bmat_.c_str(), n_, which_.c_str(), nev_, tol_, ws_.resid.data(),
                                           ncv_, ws_.v.data(), ldv_, iparam_.data(), ipntr_.data(), ws_.workd.data(),
                                           ws_.workl.data(), ws_.lworkl, ws_.rwork.data(), info_);
      return out;
    }

    std::string                                  bmat_;
    std::string                                  which_;
    int                                          n_, nev_, ncv_, ldv_;
    int                                          info_    = 0;
    int                                          info_in_ = 0;  // fed into *aupd (1 if user gave resid)
    real_type                                    tol_     = real_type{};
    Comm                                         comm_;
    Backend                                      backend_;

    // All size/type-dependent buffers live in the per-kind workspace.
    detail::Workspace<K, scalar_type, Backend>   ws_;

    std::array<int, 11>      iparam_{};
    std::array<int, 14>      ipntr_{};
  };

  template <class R, class C = SerialComm, class B = arnoldi::detail::CpuBackend>
  using SymArnoldi = Arnoldi<Kind::Sym, R, C, B>;
  template <class R, class C = SerialComm, class B = arnoldi::detail::CpuBackend>
  using NonsymArnoldi = Arnoldi<Kind::Nonsym, R, C, B>;
  template <class R, class C = SerialComm, class B = arnoldi::detail::CpuBackend>
  using HermArnoldi = Arnoldi<Kind::Herm, std::complex<R>, C, B>;
  // Complex non-Hermitian (znaupd / cnaupd). CpuBackend only.
  template <class R, class C = SerialComm, class B = arnoldi::detail::CpuBackend>
  using ComplexNonsymArnoldi = Arnoldi<Kind::Nonsym, std::complex<R>, C, B>;

}  // namespace arnoldi

#endif  // ARNOLDI_ARNOLDI_HPP
