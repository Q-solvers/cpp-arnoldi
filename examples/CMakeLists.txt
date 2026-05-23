# Included only when ARNOLDI_BUILD_EXAMPLES=ON (see parent CMakeLists.txt).

if(ARNOLDI_USE_CUDA AND NOT CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
    else()
        set(CMAKE_CUDA_ARCHITECTURES 61)  # Pascal — safe minimum baseline
    endif()
    message(STATUS "Arnoldi examples: CMAKE_CUDA_ARCHITECTURES defaulted to "
        "${CMAKE_CUDA_ARCHITECTURES} (override with -DCMAKE_CUDA_ARCHITECTURES=<cc>)")
endif()

if(ARNOLDI_BUILD_EXAMPLES)
    add_executable(example_symmetric_laplacian symmetric_laplacian.cpp)
    target_link_libraries(example_symmetric_laplacian PRIVATE arnoldi)

    # CPU twin of arnoldi_sym_cuda — same problem, for backend benchmarking.
    add_executable(example_arnoldi_sym_cpu arnoldi_sym_cpu.cpp)
    target_link_libraries(example_arnoldi_sym_cpu PRIVATE arnoldi)

    # Class-based Arnoldi<Kind, Scalar> demos (one per kind)
    foreach(_demo IN ITEMS arnoldi_sym arnoldi_nonsym arnoldi_herm arnoldi_cnonsym)
        add_executable(example_${_demo} ${_demo}.cpp)
        target_link_libraries(example_${_demo} PRIVATE arnoldi)
    endforeach()

    # C++ ports of the Fortran reference drivers, built on arnoldi::Arnoldi
    foreach(_demo IN ITEMS arnoldi_dsdrv1 arnoldi_dndrv1 arnoldi_dsdrv2 arnoldi_dndrv2
                          arnoldi_dsdrv4 arnoldi_dsdrv5 arnoldi_dsdrv6)
        add_executable(example_${_demo} ${_demo}.cpp)
        target_include_directories(example_${_demo} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(example_${_demo} PRIVATE arnoldi)
    endforeach()

    # CUDA device-matvec example (only when the CUDA backend is enabled)
    if(ARNOLDI_USE_CUDA)
        enable_language(CUDA)
        add_executable(example_arnoldi_sym_cuda arnoldi_sym_cuda.cu)
        set_target_properties(example_arnoldi_sym_cuda PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON)
        target_link_libraries(example_arnoldi_sym_cuda PRIVATE arnoldi)
    endif()

    # MPI parallel example (optional — only if MPI found)
    find_package(MPI COMPONENTS CXX QUIET)
    if(MPI_CXX_FOUND)
        add_executable(example_arnoldi_mpi arnoldi_mpi.cpp)
        target_link_libraries(example_arnoldi_mpi PRIVATE arnoldi MPI::MPI_CXX)
        message(STATUS "MPI example: example_arnoldi_mpi (mpirun -np N ./example_arnoldi_mpi)")
    endif()
endif()

# Performance + correctness benchmark against original ARPACK
if(ARNOLDI_BUILD_EXAMPLES AND ORIGINAL_ARPACK_LIB)
    enable_language(Fortran)

    # With the CUDA backend the benchmark adds a GPU-vs-Fortran tier with
    # device matvec kernels (__global__ / <<<>>>), so the .cpp must be
    # compiled by nvcc.
    if(ARNOLDI_USE_CUDA)
        enable_language(CUDA)
        set_source_files_properties(benchmark.cpp PROPERTIES LANGUAGE CUDA)
    endif()

    add_executable(bench_arpack benchmark.cpp)
    target_include_directories(bench_arpack PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(ARNOLDI_USE_CUDA)
        set_target_properties(bench_arpack PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON)
    endif()
    if(TARGET BLAS::BLAS AND TARGET LAPACK::LAPACK)
        target_link_libraries(bench_arpack PRIVATE
            arnoldi ${ORIGINAL_ARPACK_LIB} LAPACK::LAPACK BLAS::BLAS)
    else()
        target_link_libraries(bench_arpack PRIVATE
            arnoldi ${ORIGINAL_ARPACK_LIB} ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
    endif()
    target_link_libraries(bench_arpack PRIVATE ${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES})

    message(STATUS "Original ARPACK comparison enabled (lib: ${ORIGINAL_ARPACK_LIB})")
endif()

# MPI benchmark: C++ arnoldi (MPIComm) vs Fortran PARPACK. Needs MPI and a
# PARPACK build. Easiest: load an arpack-ng module so find_package(arpackng)
# exposes PARPACK::PARPACK; otherwise pass -DARNOLDI_PARPACK_LIB=/path/libparpack
# (and -DORIGINAL_ARPACK_LIB=/path/libarpack).
if(ARNOLDI_BUILD_EXAMPLES)
    find_package(MPI COMPONENTS CXX Fortran QUIET)
    find_package(arpackng QUIET)
    if(MPI_CXX_FOUND AND (TARGET PARPACK::PARPACK OR ARNOLDI_PARPACK_LIB))
        enable_language(Fortran)
        add_executable(bench_parpack arnoldi_vs_parpack.cpp)
        target_link_libraries(bench_parpack PRIVATE arnoldi MPI::MPI_CXX)
        if(TARGET MPI::MPI_Fortran)
            target_link_libraries(bench_parpack PRIVATE MPI::MPI_Fortran)
        endif()
        if(TARGET PARPACK::PARPACK)
            target_link_libraries(bench_parpack PRIVATE PARPACK::PARPACK)
        else()
            target_link_libraries(bench_parpack PRIVATE ${ARNOLDI_PARPACK_LIB} ${ORIGINAL_ARPACK_LIB})
        endif()
        target_link_libraries(bench_parpack PRIVATE ${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES})
        message(STATUS "PARPACK MPI benchmark enabled (bench_parpack; run via mpirun/srun -n N)")
    endif()
endif()
