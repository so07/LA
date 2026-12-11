# 5. State of the Art: HPC Libraries (as of ~2025; verify versions)

Previous: [4. HPC fundamentals](04_hpc_fundamentals.md) | [Index](../README.md) | Next: [6. Study plan](06_study_plan.md)

## 5.1 Dense kernels and LAPACK-level (single node, multicore, GPU)

| Library | Language / target | Notes |
|---|---|---|
| **Reference BLAS/LAPACK** (netlib) | Fortran | Reference, slow. LAPACK 3.12 has 2-stage eigensolvers, Dynamic Mode Decomposition etc. |
| **OpenBLAS** | C/asm, CPU | Default in NumPy/SciPy wheels, open, good performance on x86/ARM/POWER |
| **BLIS** (+ libFLAME) | C, CPU | Modern framework, flexible, strong on AMD/ARM; basis of AOCL |
| **Intel oneMKL** | CPU + Intel GPU (SYCL) | Very optimized for Intel, includes ScaLAPACK, PARDISO, FEAST, sparse BLAS, FFT |
| **AMD AOCL** | AMD CPU | BLIS + libFLAME + ScaLAPACK + FFTW + sparse |
| **NVIDIA NVPL** | Grace/ARM CPU | BLAS/LAPACK for NVIDIA Grace |
| **Arm Performance Libraries** | ARM | Tuned for Neoverse, Fujitsu A64FX has its own SSL II |
| **Apple Accelerate** | Apple Silicon | |
| **cuBLAS / cuBLASLt / cuBLASMp** | NVIDIA GPU | GEMM, multi-node distributed GEMM (cuBLASMp) |
| **cuSOLVER / cuSOLVERMp** | NVIDIA GPU | Dense LU, QR, Cholesky, `syevd`, SVD; MP = multi-GPU, multi-node distributed |
| **rocBLAS / hipBLAS / rocSOLVER** | AMD GPU | Counterparts for ROCm (MI250X, MI300A/X) |
| **oneMKL (SYCL)** | Intel GPU | |
| **MAGMA** | CPU + GPU hybrid | LAPACK-like API on GPUs, mixed precision, batched |
| **SLATE** | C++, MPI + GPU | Modern replacement of ScaLAPACK (ECP), supports CUDA/ROCm/SYCL, tiled, LAPACK/ScaLAPACK compat API |
| **PLASMA** | CPU tile algorithms (OpenMP tasks) | Multicore LAPACK replacement |
| **DPLASMA / Chameleon** | PaRSEC / StarPU runtimes | Distributed task-based dense LA |
| **Eigen** | C++ header-only | Convenient, small/medium; can call BLAS/LAPACK backend |
| **Armadillo, Blaze, xtensor, Boost.uBLAS** | C++ | Higher-level C++ wrappers |
| **LIBXSMM** | CPU small GEMM JIT | Used in CP2K, NWChem, etc. |
| **Julia `LinearAlgebra`, MKL.jl, Octavian.jl** | Julia | |

## 5.2 Dense distributed eigensolvers (key for electronic structure)

| Library | Key point |
|---|---|
| **ScaLAPACK** (`pdsyevd`, `pdsyevr`, `pdsygvx`) | Classic distributed LAPACK on top of BLACS/MPI, 2D block-cyclic. Mature but aging, weak on GPUs, poor scaling for eigenproblems |
| **ELPA** | Dedicated dense Hermitian (generalized) eigensolver; one-stage and two-stage (ELPA2); AVX/AVX-512, NVIDIA/AMD/Intel GPU kernels. Standard in FHI-aims, CP2K, Quantum ESPRESSO, SIESTA, CASTEP, GPAW (via ELSI), etc. Typically several times faster than ScaLAPACK at scale |
| **EigenExa** | RIKEN, Fugaku: tridiagonalization to pentadiagonalization, extreme scale |
| **SLATE** | `heev`, `hegv` in a modern C++ design |
| **MAGMA** `magma_dsyevd_m/gpu`, **cuSOLVERMp** `syevd` | GPU dense eigensolvers |
| **DLA-Future / DLA-interface** (CSCS) | HPX-based task approach for GPU-accelerated eigensolvers on Alps/CSCS |
| **ELSI** | Unified interface to ELPA, EigenExa, SLEPc-SIPs, NTPoly, PEXSI, OMM, MAGMA: for electronic structure codes |

## 5.3 Sparse linear algebra frameworks

| Library | Scope |
|---|---|
| **PETSc** (+ `petsc4py`) | Distributed Krylov (KSP), preconditioners (PC), nonlinear (SNES), time stepping, GPU backends (CUDA/HIP/Kokkos/SYCL). Interfaces to hypre, MUMPS, SuperLU_DIST, etc. |
| **SLEPc** (+ `slepc4py`) | Eigenvalue/SVD/matrix-function solvers on top of PETSc: Krylov–Schur, Lanczos, Arnoldi, Jacobi–Davidson, LOBPCG, CISS (contour), spectrum slicing, shift-and-invert. Highly recommended entry point for sparse eigenproblems |
| **Trilinos** | Sandia: Belos (Krylov), Anasazi (eigen), Ifpack2, MueLu (AMG), Tpetra, Amesos2 (direct), Kokkos |
| **hypre** | BoomerAMG, PFMG, SMG, AMS/ADS for Maxwell/Div, structured/unstructured, GPU support |
| **Ginkgo** | Modern C++ library for GPU-focused sparse solvers, batched solvers, mixed precision, performance-portable (CUDA/HIP/SYCL/OpenMP) |
| **Kokkos Kernels** | Performance-portable sparse/dense kernels |
| **NVIDIA AmgX** | GPU AMG |
| **cuSPARSE, cuDSS** | NVIDIA sparse BLAS and sparse direct solver (cuDSS), **rocSPARSE, hipSPARSE, rocALUTION** for AMD |
| **oneMKL sparse** | Intel sparse BLAS and Inspector-Executor; PARDISO |
| **SuiteSparse** | UMFPACK, CHOLMOD, KLU, SPQR, GraphBLAS; mostly single node (some GPU CHOLMOD/SPQR) |
| **MUMPS** | Distributed multifrontal sparse direct, LU/LDLT, BLR, out-of-core |
| **SuperLU / SuperLU_DIST** | Supernodal LU, GPU support in SuperLU_DIST |
| **PARDISO / Pardiso Project** | Direct solver, shared memory (oneMKL) and distributed |
| **STRUMPACK** | Sparse direct with low-rank compression, preconditioners (HSS/BLR/HODLR) |
| **PaStiX, Qr_mumps, ShyLU** | Other direct solvers (INRIA, Trilinos) |
| **Eigen / Armadillo sparse** | Simple single-node sparse |
| **Metis / ParMETIS / Scotch / KaHIP** | Graph partitioning and ordering |
| **DBCSR** | Distributed block-compressed-sparse-row matrices (CP2K) |
| **NTPoly** | Sparse matrix polynomial/function evaluation (purification) |

## 5.4 Sparse eigen-specific

| Library | Method | Note |
|---|---|---|
| **ARPACK / ARPACK-NG / PARPACK** | Implicitly restarted Arnoldi/Lanczos | Under SciPy `eigs`/`eigsh`, MATLAB `eigs`; aging but still widely used |
| **SLEPc** | Many | Most complete and actively developed |
| **PRIMME** | Block Jacobi–Davidson/GD+k, preconditioned, SVD | Robust for hard problems and interior eigenvalues |
| **Anasazi** (Trilinos) | LOBPCG, block KS, Davidson | |
| **FEAST** (Intel MKL, FEAST solver, FEAST in SLEPc as CISS) | Contour integration | Good for many eigenpairs in an interval |
| **ChASE** | Chebyshev accelerated subspace, GPU, MPI | Sequences of correlated eigenproblems (SCF) |
| **BLOPEX / LOBPCG** (SciPy `lobpcg`, hypre) | LOBPCG | |
| **Spectra (C++), Arpack++** | Wrappers | Header-only convenience |
| **KSPACK, Pyscf davidson, Psi4/Molpro davidson** | Application-level Davidson implementations | |

## 5.5 Tensor / chemistry-oriented
- **TiledArray, ExaTENSOR, CTF (Cyclops Tensor Framework), TAMM (NWChemEx), cuTENSOR, TBLIS, libtensor, ITensor, TensorNetwork libraries**: tensor contractions mapped to GEMM; used by CC, DMRG.
- **ELSI, libint, libcint, libxc, GauXC**: integrals and XC with chemistry flavour.
- **DBCSR, NTPoly, PEXSI**: linear scaling DFT.

## 5.6 High-level environments
- **Python**: NumPy/SciPy (`scipy.linalg`, `scipy.sparse.linalg`, `eigh`, `eigsh`, `cg`, `gmres`), **CuPy** (GPU), **JAX**/**PyTorch** (autodiff + GPU linear algebra), **mpi4py**, **petsc4py/slepc4py**, **Dask**.
- **Julia**: built-in `LinearAlgebra`, `IterativeSolvers.jl`, `KrylovKit.jl`, `ArnoldiMethod.jl`, `PETSc.jl`, `MPI.jl`.
- **Fortran/C++**: direct LAPACK/BLAS calls, or Eigen/Armadillo.
- **MATLAB/Octave**: prototyping.

## 5.7 What to use: quick guide

| Need | First choice |
|---|---|
| Prototype anything | NumPy/SciPy |
| Dense LA on one CPU node | OpenBLAS/BLIS/MKL/AOCL through LAPACK |
| Dense LA on GPU | cuSOLVER / rocSOLVER, MAGMA |
| Distributed dense, general | SLATE (modern) or ScaLAPACK (legacy codes) |
| Distributed dense symmetric eigensolver | **ELPA** (via ELSI) |
| Sparse linear systems, direct | MUMPS, SuperLU_DIST, PARDISO, cuDSS |
| Sparse linear systems, iterative, large scale | PETSc/hypre/Trilinos; Ginkgo on GPU |
| Sparse eigenproblems | **SLEPc**, PRIMME, ChASE; ARPACK for simple single-node |
| Matrix-free chemistry (CI/TDDFT) | Custom block Davidson or PRIMME/SLEPc |
| Low-rank approximation | Randomized SVD (SciPy, RandLAPACK), STRUMPACK |
| Small matrices in large batches | MAGMA batched, cuBLAS batched, LIBXSMM |

## 5.8 Trends to keep an eye on
- GPU-first design (cuSOLVERMp, SLATE, DLA-Future, rocSOLVER); NVIDIA Grace Hopper/Blackwell, AMD MI300, Intel Aurora (PVC).
- Mixed precision and emulated FP64 via tensor cores (Ozaki scheme).
- Randomized LAPACK (RandLAPACK).
- Performance portability (Kokkos, SYCL, OpenMP offload) and C++ standardization (`std::linalg`).
- Batched and tile-based task runtimes.
- Machine-learning-oriented preconditioners and data-driven eigensolver initial guesses (research).

Previous: [4. HPC fundamentals](04_hpc_fundamentals.md) | [Index](../README.md) | Next: [6. Study plan](06_study_plan.md)
