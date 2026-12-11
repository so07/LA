# 4. HPC Fundamentals

Previous: [3. Eigenproblems](03_eigenproblems.md) | [Index](../README.md) | Next: [5. HPC libraries](05_hpc_libraries.md)

## 4.1 Why algorithms look the way they do
- **Memory wall**: moving data costs far more than a flop. Algorithms are redesigned to maximize reuse in cache.
- **Roofline model**: attainable performance $=\min(P_{peak},\ I\cdot B_{mem})$, with arithmetic intensity $I$ in flop/byte.
  - BLAS-1 (axpy, dot) and BLAS-2 (gemv, SpMV): memory bound.
  - BLAS-3 (gemm): compute bound. **Blocked algorithms recast everything in terms of GEMM.**
- **Sparse matrix–vector** (CSR, ELL, SELL-C-σ, BSR) is memory bound: bandwidth decides speed.

## 4.2 BLAS / LAPACK layering
- **BLAS 1/2/3**: vector, matrix–vector, matrix–matrix primitives (`daxpy`, `dgemv`, `dgemm`, `dsyrk`, `dtrsm`).
- **LAPACK**: factorizations and eigensolvers on top of BLAS (`dgesv`, `dposv`, `dgeqrf`, `dsyevd`, `dgesdd`).
- Interfaces: Fortran, **CBLAS/LAPACKE**, and new batched/standardized (e.g., BLAS-like extensions, `std::linalg` in C++26).
- Naming: `d` double, `s` single, `z` complex double, `c` complex single; `ge` general, `sy`/`he` symmetric/Hermitian, `po` SPD, `tr` triangular.

## 4.3 Parallelism levels
1. **SIMD/vectorization** (AVX2, AVX-512, NEON, SVE).
2. **Shared memory threading**: OpenMP, pthreads, TBB. Beware of oversubscription (set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`).
3. **Distributed memory**: MPI. Data distribution matters:
   - **2D block-cyclic** distribution (ScaLAPACK, ELPA, SLATE): load balance for factorizations.
   - Sparse: row partitioning, graph partitioning (METIS).
4. **Accelerators**: CUDA (NVIDIA), ROCm/HIP (AMD), SYCL/oneAPI (Intel). Host-device transfers are the bottleneck; keep data on GPU.
5. **Task-based runtimes**: StarPU, PaRSEC, OpenMP tasks, Legion, HPX: PLASMA, DPLASMA, Chameleon, SLATE.
6. **Performance portability layers**: Kokkos, RAJA, SYCL, OpenMP offload.

## 4.4 Modern algorithmic themes
- **Communication-avoiding** (CA-LU, TSQR, CA-GMRES): reduce messages and data movement.
- **Mixed precision** (FP64+FP32+FP16/BF16/FP8 tensor cores): iterative refinement, Ozaki-scheme emulation of FP64 GEMM using integer/low-precision units.
- **Batched small matrices** (cuBLAS batched, MAGMA batched, LIBXSMM): many small problems (chemistry blocks).
- **Low-rank/hierarchical compression**: BLR, HSS, $\mathcal{H}^2$.
- **Randomized numerical linear algebra** (RandNLA): sketching, randomized SVD, sketched least squares.
- **Reproducibility**: ReproBLAS, deterministic reductions.
- **Exascale co-design**: ECP (Exascale Computing Project) libraries: SLATE, Ginkgo, hypre, PETSc, Trilinos, STRUMPACK, SuperLU_DIST, heFFTe, xSDK ecosystem.

## 4.5 Scaling metrics
- **Strong scaling**: fixed problem, more cores (Amdahl). **Weak scaling**: problem grows with cores (Gustafson).
- Efficiency $E=T_1/(pT_p)$. Dense eigensolvers usually stop strong scaling at a few thousand cores for $n\sim 10^5$.

Previous: [3. Eigenproblems](03_eigenproblems.md) | [Index](../README.md) | Next: [5. HPC libraries](05_hpc_libraries.md)
