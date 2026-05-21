#ifndef ARNOLDI_COMM_HPP
#define ARNOLDI_COMM_HPP

// Communicator abstraction for distributed (MPI) or serial ARPACK solves.
//
// SerialComm (default) — all reductions are identity; compiles to no-ops.
//
// Users can provide their own Comm type satisfying:
//   T    allreduce_sum(T local)          const;   // scalar reduce
//   void allreduce_sum(T* data, int n)   const;   // in-place array reduce
//   int  rank()                          const;   // local rank in the comm (0 for serial)
//
// rank() is consumed by getv0 to seed larnv differently on each rank so
// that the random starting vector is not tiled across ranks (PARPACK's
// pdlarnv does the same).
//
// See arpack/mpi.hpp for an MPI-aware implementation.

namespace arnoldi {

  struct SerialComm {
    template <typename T>
    T allreduce_sum(T v) const noexcept {
      return v;
    }

    template <typename T>
    void allreduce_sum(T*, int) const noexcept {}

    int rank() const noexcept { return 0; }
  };

}  // namespace arnoldi

#endif  // ARNOLDI_COMM_HPP
