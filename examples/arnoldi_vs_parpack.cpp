// MPI benchmark: C++ arnoldi::Arnoldi (+ MPIComm) vs Fortran PARPACK.
//
// One large distributed matrix (global N, default 50000) per solver kind:
//   - symmetric            : pdsaupd / pdseupd   vs Arnoldi<Sym,    double>
//   - nonsymmetric real    : pdnaupd / pdneupd   vs Arnoldi<Nonsym, double>
//   - nonsymmetric complex : pznaupd / pzneupd   vs Arnoldi<Nonsym, complex<double>>
//
// Each rank owns a contiguous row block; the matrix is tridiagonal (off-diagonal
// -1), so the matvec needs only a one-element halo exchange with neighbours.
//
// Operator: a Laplacian-like band tridiag(-1, 2, -1) plus four large, isolated
// diagonal "outliers" spread across the domain. We seek the four largest-
// magnitude (LM) eigenvalues = those outliers:
//   sym / real    : real outliers                  (real, well-separated spectrum)
//   complex       : complex outliers               (complex spectrum)
// The outliers are isolated (well-separated, far above the band), so they are
// well-conditioned and converge fast in regular mode — both solvers AGREE to
// ~1e-13. The Krylov iteration (matvec halo exchange + distributed reorth) still
// exercises every rank, so the parallel comparison is representative. We avoid
// the 1D Laplacian's extreme eigenvalues (which cluster at large N and converge
// painfully slowly) and genuine convection-diffusion (exponentially ill-
// conditioned at large N — uncomputable to agreement by ANY solver).
//
// Build (CMake, with ARNOLDI_PARPACK_LIB set): target bench_parpack.
// Run:  mpirun -np 4 ./bench_parpack [N]

#include <mpi.h>

#include <arnoldi/arnoldi.hpp>
#include <arnoldi/mpi.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

using cd = std::complex<double>;

// PARPACK reverse-communication entry points (serial ARPACK args, with the MPI
// communicator handle prepended). `comm` is a Fortran integer (MPI_Fint).
extern "C" {
void pdsaupd_(int* comm, int* ido, const char* bmat, const int* n, const char* which, const int* nev, const double* tol,
              double* resid, const int* ncv, double* v, const int* ldv, int* iparam, int* ipntr, double* workd, double* workl,
              const int* lworkl, int* info);
void pdseupd_(int* comm, const int* rvec, const char* howmny, int* select, double* d, double* z, const int* ldz,
              const double* sigma, const char* bmat, const int* n, const char* which, const int* nev, const double* tol,
              double* resid, const int* ncv, double* v, const int* ldv, int* iparam, int* ipntr, double* workd, double* workl,
              const int* lworkl, int* info);
void pdnaupd_(int* comm, int* ido, const char* bmat, const int* n, const char* which, const int* nev, const double* tol,
              double* resid, const int* ncv, double* v, const int* ldv, int* iparam, int* ipntr, double* workd, double* workl,
              const int* lworkl, int* info);
void pdneupd_(int* comm, const int* rvec, const char* howmny, int* select, double* dr, double* di, double* z, const int* ldz,
              const double* sigmar, const double* sigmai, double* workev, const char* bmat, const int* n, const char* which,
              const int* nev, const double* tol, double* resid, const int* ncv, double* v, const int* ldv, int* iparam,
              int* ipntr, double* workd, double* workl, const int* lworkl, int* info);
void pznaupd_(int* comm, int* ido, const char* bmat, const int* n, const char* which, const int* nev, const double* tol,
              cd* resid, const int* ncv, cd* v, const int* ldv, int* iparam, int* ipntr, cd* workd, cd* workl,
              const int* lworkl, double* rwork, int* info);
void pzneupd_(int* comm, const int* rvec, const char* howmny, int* select, cd* d, cd* z, const int* ldz, const cd* sigma,
              cd* workev, const char* bmat, const int* n, const char* which, const int* nev, const double* tol, cd* resid,
              const int* ncv, cd* v, const int* ldv, int* iparam, int* ipntr, cd* workd, cd* workl, const int* lworkl,
              double* rwork, int* info);
}

template <typename T>
static MPI_Datatype mpi_dt();
template <>
MPI_Datatype mpi_dt<double>() { return MPI_DOUBLE; }
template <>
MPI_Datatype mpi_dt<cd>() { return MPI_CXX_DOUBLE_COMPLEX; }

// Distributed tridiagonal operator: per-row local diagonal `dloc`, constant
// off-diagonal `off`, one-element halo exchange with rank-1 / rank+1.
template <typename T>
struct DistTridiag {
    int      rank, nprocs, n_local, N, goff;
    const T* dloc;
    T        off;
    void operator()(const T* x, T* y) const {
        T            lg{}, rg{};
        MPI_Request  rq[4];
        int          nr = 0;
        MPI_Datatype dt = mpi_dt<T>();
        if (rank > 0) {
            MPI_Isend(&x[0], 1, dt, rank - 1, 0, MPI_COMM_WORLD, &rq[nr++]);
            MPI_Irecv(&lg, 1, dt, rank - 1, 1, MPI_COMM_WORLD, &rq[nr++]);
        }
        if (rank < nprocs - 1) {
            MPI_Isend(&x[n_local - 1], 1, dt, rank + 1, 1, MPI_COMM_WORLD, &rq[nr++]);
            MPI_Irecv(&rg, 1, dt, rank + 1, 0, MPI_COMM_WORLD, &rq[nr++]);
        }
        MPI_Waitall(nr, rq, MPI_STATUSES_IGNORE);
        for (int i = 0; i < n_local; ++i) {
            T v = dloc[i] * x[i];
            if (i > 0)
                v += off * x[i - 1];
            else if (goff > 0)
                v += off * lg;
            if (i < n_local - 1)
                v += off * x[i + 1];
            else if (goff + n_local < N)
                v += off * rg;
            y[i] = v;
        }
    }
};

// Local diagonal: a constant band value `bulk`, overlaid with the global
// outliers that fall in this rank's row range.
template <typename T>
static std::vector<T> build_diag(int n_local, int goff, T bulk, const std::vector<std::pair<int, T>>& outliers) {
    std::vector<T> d(n_local, bulk);
    for (const auto& gv : outliers)
        if (gv.first >= goff && gv.first < goff + n_local) d[gv.first - goff] = gv.second;
    return d;
}

// Greedy nearest-neighbour eigenvalue match (robust to ordering / conjugates).
static double eig_max_error(std::vector<cd> a, std::vector<cd> b) {
    double            m = 0;
    int               k = std::min(a.size(), b.size());
    std::vector<char> used(b.size(), 0);
    for (int i = 0; i < k; ++i) {
        int best = -1; double bd = 1e300;
        for (int j = 0; j < (int)b.size(); ++j) {
            if (used[j]) continue;
            double d = std::abs(a[i] - b[j]);
            if (d < bd) { bd = d; best = j; }
        }
        if (best < 0) break;
        used[best] = 1;
        m = std::max(m, bd / std::max(1e-300, std::abs(a[i])));
    }
    return m;
}

static double wtime_max(double local) {
    double g;
    MPI_Allreduce(&local, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return g;
}

struct Row {
    const char* name;
    double t_cpp, t_f90;
    int    nc_cpp, nc_f90;
    double err;
};

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int N = (argc > 1) ? std::atoi(argv[1]) : 50000;
    if (N % nprocs != 0) {
        if (rank == 0) std::printf("N=%d must be divisible by nprocs=%d\n", N, nprocs);
        MPI_Finalize();
        return 1;
    }
    const int n_local = N / nprocs, goff = rank * n_local;
    const int nev = 4, ncv = 50, maxiter = 2000;
    const double tol = 0.0;

    arnoldi::MPIComm comm(MPI_COMM_WORLD);
    int              fcomm = MPI_Comm_c2f(MPI_COMM_WORLD);
    std::vector<Row> rows;

    // Four isolated outlier eigenvalues, spread across the domain, sought via LM.
    const int o0 = N / 8, o1 = 3 * N / 8, o2 = 5 * N / 8, o3 = 7 * N / 8;

    // ---------- 1. SYMMETRIC : band + real outliers, pdsaupd/pdseupd ----------
    {
        std::vector<double>  dloc = build_diag<double>(n_local, goff, 2.0,
                                                       {{o0, 1000.0}, {o1, 600.0}, {o2, 360.0}, {o3, 216.0}});
        DistTridiag<double>  A{rank, nprocs, n_local, N, goff, dloc.data(), -1.0};
        // C++
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        arnoldi::Arnoldi<arnoldi::Kind::Sym, double, arnoldi::MPIComm> s("I", n_local, "LM", nev, ncv, comm);
        s.tol(tol).maxiter(maxiter).mode(1).ishift(1);
        s.solve(A);
        auto rc = s.eigenpairs(false);
        double tcpp = wtime_max(MPI_Wtime() - t0);
        std::vector<cd> ec;
        for (int i = 0; i < s.num_converged(); ++i) ec.push_back(cd(rc.values[i], 0));

        // PARPACK
        int ldv = n_local, lworkl = ncv * (ncv + 8), ido = 0, info = 0, rvec = 1, nc;
        double sigma = 0, t = tol;
        std::vector<double> resid(n_local), v((size_t)ldv * ncv), workd(3 * n_local), workl(lworkl), d(ncv);
        std::vector<int>    sel(ncv); int iparam[11] = {}, ipntr[11] = {};
        iparam[0] = 1; iparam[2] = maxiter; iparam[6] = 1;
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        while (true) {
            pdsaupd_(&fcomm, &ido, "I", &n_local, "LM", &nev, &t, resid.data(), &ncv, v.data(), &ldv, iparam, ipntr,
                     workd.data(), workl.data(), &lworkl, &info);
            if (ido == -1 || ido == 1) A(&workd[ipntr[0] - 1], &workd[ipntr[1] - 1]); else break;
        }
        pdseupd_(&fcomm, &rvec, "A", sel.data(), d.data(), v.data(), &ldv, &sigma, "I", &n_local, "LM", &nev, &t,
                 resid.data(), &ncv, v.data(), &ldv, iparam, ipntr, workd.data(), workl.data(), &lworkl, &info);
        double tf90 = wtime_max(MPI_Wtime() - t0);
        nc = iparam[4];
        std::vector<cd> ef;
        for (int i = 0; i < nc; ++i) ef.push_back(cd(d[i], 0));
        rows.push_back({"sym", tcpp, tf90, (int)ec.size(), nc, eig_max_error(ec, ef)});
    }

    // ---------- 2. NONSYMMETRIC REAL : band + real outliers, pdnaupd/pdneupd ----------
    {
        std::vector<double> dloc = build_diag<double>(n_local, goff, 2.0,
                                                      {{o0, 1000.0}, {o1, 600.0}, {o2, 360.0}, {o3, 216.0}});
        DistTridiag<double> A{rank, nprocs, n_local, N, goff, dloc.data(), -1.0};
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        arnoldi::Arnoldi<arnoldi::Kind::Nonsym, double, arnoldi::MPIComm> s("I", n_local, "LM", nev, ncv, comm);
        s.tol(tol).maxiter(maxiter).mode(1).ishift(1);
        s.solve(A);
        auto rc = s.eigenpairs(false);
        double tcpp = wtime_max(MPI_Wtime() - t0);
        std::vector<cd> ec;
        for (int i = 0; i < s.num_converged(); ++i) ec.push_back(cd(rc.values_re[i], rc.values_im[i]));

        int ldv = n_local, lworkl = 3 * ncv * ncv + 6 * ncv, ido = 0, info = 0, rvec = 1, nc;
        double sigmar = 0, sigmai = 0, t = tol;
        std::vector<double> resid(n_local), v((size_t)ldv * ncv), workd(3 * n_local), workl(lworkl);
        std::vector<double> dr(ncv + 1), di(ncv + 1), workev(3 * ncv);
        std::vector<int>    sel(ncv); int iparam[11] = {}, ipntr[14] = {};
        iparam[0] = 1; iparam[2] = maxiter; iparam[6] = 1;
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        while (true) {
            pdnaupd_(&fcomm, &ido, "I", &n_local, "LM", &nev, &t, resid.data(), &ncv, v.data(), &ldv, iparam, ipntr,
                     workd.data(), workl.data(), &lworkl, &info);
            if (ido == -1 || ido == 1) A(&workd[ipntr[0] - 1], &workd[ipntr[1] - 1]); else break;
        }
        pdneupd_(&fcomm, &rvec, "A", sel.data(), dr.data(), di.data(), v.data(), &ldv, &sigmar, &sigmai, workev.data(), "I",
                 &n_local, "LM", &nev, &t, resid.data(), &ncv, v.data(), &ldv, iparam, ipntr, workd.data(), workl.data(),
                 &lworkl, &info);
        double tf90 = wtime_max(MPI_Wtime() - t0);
        nc = iparam[4];
        std::vector<cd> ef;
        for (int i = 0; i < nc; ++i) ef.push_back(cd(dr[i], di[i]));
        rows.push_back({"nonsym-real", tcpp, tf90, (int)ec.size(), nc, eig_max_error(ec, ef)});
    }

    // ---------- 3. NONSYMMETRIC COMPLEX : band + complex outliers, pznaupd/pzneupd ----------
    {
        std::vector<cd> dloc = build_diag<cd>(n_local, goff, cd(2.0, 0.0),
                                              {{o0, cd(1000.0, 120.0)}, {o1, cd(600.0, -90.0)},
                                               {o2, cd(360.0, 70.0)}, {o3, cd(216.0, -50.0)}});
        DistTridiag<cd> A{rank, nprocs, n_local, N, goff, dloc.data(), cd(-1.0, 0.0)};
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        arnoldi::Arnoldi<arnoldi::Kind::Nonsym, cd, arnoldi::MPIComm> s("I", n_local, "LM", nev, ncv, comm);
        s.tol(tol).maxiter(maxiter).mode(1).ishift(1);
        s.solve(A);
        auto rc = s.eigenpairs(false);
        double tcpp = wtime_max(MPI_Wtime() - t0);
        std::vector<cd> ec(rc.values.begin(), rc.values.begin() + s.num_converged());

        int ldv = n_local, lworkl = 3 * ncv * ncv + 5 * ncv, ido = 0, info = 0, rvec = 1, nc;
        cd  sigma(0, 0); double t = tol;
        std::vector<cd>     resid(n_local), v((size_t)ldv * ncv), workd(3 * n_local), workl(lworkl), d(nev + 1), workev(2 * ncv);
        std::vector<double> rwork(ncv);
        std::vector<int>    sel(ncv); int iparam[11] = {}, ipntr[14] = {};
        iparam[0] = 1; iparam[2] = maxiter; iparam[6] = 1;
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        while (true) {
            pznaupd_(&fcomm, &ido, "I", &n_local, "LM", &nev, &t, resid.data(), &ncv, v.data(), &ldv, iparam, ipntr,
                     workd.data(), workl.data(), &lworkl, rwork.data(), &info);
            if (ido == -1 || ido == 1) A(&workd[ipntr[0] - 1], &workd[ipntr[1] - 1]); else break;
        }
        pzneupd_(&fcomm, &rvec, "A", sel.data(), d.data(), v.data(), &ldv, &sigma, workev.data(), "I", &n_local, "LM", &nev,
                 &t, resid.data(), &ncv, v.data(), &ldv, iparam, ipntr, workd.data(), workl.data(), &lworkl, rwork.data(),
                 &info);
        double tf90 = wtime_max(MPI_Wtime() - t0);
        nc = iparam[4];
        std::vector<cd> ef(d.begin(), d.begin() + nc);
        rows.push_back({"nonsym-complex", tcpp, tf90, (int)ec.size(), nc, eig_max_error(ec, ef)});
    }

    if (rank == 0) {
        std::printf("\n========================================================================\n");
        std::printf(" C++ arnoldi (MPIComm) vs PARPACK   N=%d  ranks=%d  n_local=%d  nev=%d ncv=%d\n",
                    N, nprocs, n_local, nev, ncv);
        std::printf("========================================================================\n");
        std::printf(" %-16s %12s %12s %8s  %4s/%4s  %10s  %s\n",
                    "Solver", "C++ s", "PARPACK s", "Ratio", "Nc++", "Npar", "max|dEig|", "Status");
        std::printf(" %s\n", std::string(72, '-').c_str());
        bool all_ok = true;
        for (auto& r : rows) {
            double ratio = r.t_cpp > 0 ? r.t_f90 / r.t_cpp : 0.0;
            bool   ok = r.err < 1e-9 && r.nc_cpp >= nev && r.nc_f90 >= nev;
            all_ok &= ok;
            std::printf(" %-16s %12.4f %12.4f %7.2fx  %4d/%4d  %10.2e  %s\n",
                        r.name, r.t_cpp, r.t_f90, ratio, r.nc_cpp, r.nc_f90, r.err, ok ? "OK" : "FAIL");
        }
        std::printf("========================================================================\n");
        std::printf(" OVERALL: %s   (ratio > 1 => C++ faster)\n", all_ok ? "PASS" : "FAIL");
    }

    MPI_Finalize();
    return 0;
}
