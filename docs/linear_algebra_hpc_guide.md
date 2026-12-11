# Linear Algebra for HPC: Linear Systems and Eigenproblems
Study guide for a physical chemist. From zero to the HPC library landscape.

---

## 0. Roadmap

| Step | Topic | Goal |
|------|-------|------|
| 1 | Foundations | Special matrices, linear systems, eigenvalues, SVD |
| 2 | Numerical cost of algorithms | Flop counts, arithmetic intensity |
| 3 | Linear systems $Ax=b$ | Direct and iterative methods, preconditioning |
| 4 | Eigenproblems $Ax=\lambda x$ | Dense and sparse, standard and generalized |
| 5 | HPC fundamentals | Memory hierarchy, BLAS, parallelism, roofline |
| 6 | Library landscape | What to call, when, and why |
| 7 | Practice | Exercises and benchmarks |

---

## 1. Foundations

### 1.1 Special matrices
They determine which algorithm applies:
- Symmetric/Hermitian $A=A^H$ (real eigenvalues, orthogonal eigenvectors). Most of chemistry.
- Symmetric positive definite (SPD): $x^HAx>0$. Overlap $S$ is SPD. Enables Cholesky and CG.
- Orthogonal/unitary, diagonal, triangular, banded, sparse, Toeplitz.
- Normal, non-normal (non-Hermitian: coupled cluster Jacobian, TDDFT/RPA, Liouvillian).

### 1.2 Matrix factorizations
A **factorization** (decomposition) writes $A$ as a product of simpler matrices (triangular, orthogonal, diagonal). Hard problems then become sequences of easy ones. Almost every dense solver in LAPACK is a factorization plus cheap triangular or orthogonal applications.

| Factorization | Form | Requirements | Typical use |
|---|---|---|---|
| LU | $PA=LU$ | square, nonsingular | solve $Ax=b$, determinant |
| Cholesky | $A=LL^T$ | SPD | SPD systems, generalized eigenproblem reduction, density fitting |
| $LDL^T$ | $A=LDL^T$ | symmetric indefinite | symmetric indefinite systems |
| QR | $A=QR$ | any $m\times n$ | least squares, orthogonalization, QR algorithm |
| Eigendecomposition | $A=V\Lambda V^{-1}$ | square, diagonalizable | spectra, normal modes, SCF (Hermitian: $A=Q\Lambda Q^H$) |
| Schur | $A=QTQ^H$ | square | stable eigenvalues of non-normal matrices |
| SVD | $A=U\Sigma V^H$ | any $m\times n$ | rank, pseudo-inverse, low-rank approximation, $\kappa(A)=\sigma_{\max}/\sigma_{\min}$ |

**Why factorize**
- **Factor once, solve many times**: the factorization costs $O(n^3)$, each extra right-hand side only $O(n^2)$ (forward then back substitution: $Ly=Pb$, $Ux=y$).
- **No explicit inverse**: solving with the factors is cheaper and more accurate than forming $A^{-1}$.
- **Stability**: orthogonal factors ($Q$, $U$, $V$) do not amplify rounding errors. QR or SVD is preferred over the normal equations $A^TAx=A^Tb$, which square the condition number.
- **Structure**: triangular and diagonal factors are trivial to use. Pivoting ($P$) keeps LU stable.
- **HPC**: blocked algorithms spend most flops in GEMM (BLAS-3), so factorizations run near peak (see section 5).

**Quick choice**
- General square system: LU with partial pivoting.
- SPD system: Cholesky.
- Overdetermined, or rank-deficient least squares: QR, or SVD.
- Rank, compression, ill-conditioning: SVD.
- Eigenvalues: eigendecomposition or Schur.

### 1.3 Linear systems
$$Ax=b,\qquad A\in\mathbb{R}^{n\times n},\ x,b\in\mathbb{R}^n$$
- **Never compute $A^{-1}$ explicitly**: it costs more and is less accurate than solving $Ax=b$ directly. Even $x=A^{-1}b$ is written but computed through a factorization.
- **Triangular systems** are trivial to solve ($O(n^2)$ by substitution). Direct methods reduce a general system to triangular ones ($A=LU$, $A=LL^T$, $A=QR$).
- **Direct vs iterative**: direct methods give the exact answer (up to rounding) in a finite number of steps; iterative methods build a sequence $x_0,x_1,\dots\to x$ using only products $Av$, which suits huge sparse or matrix-free problems.
- **Many right-hand sides**: $AX=B$ with $X,B\in\mathbb{R}^{n\times k}$. Factor once, then solve cheaply for each column.
- **Link with eigenproblems**: $A$ is singular exactly when $0$ is an eigenvalue. Shift-and-invert eigensolvers solve a system $(A-\sigma I)y=v$ at each step.

### 1.4 Eigenvalues and eigenvectors
$$Ax=\lambda x$$
- **Spectral theorem**: Hermitian $A = Q\Lambda Q^H$, $Q$ unitary, $\Lambda$ real diagonal.
- **Generalized problem** (non-orthogonal basis): $Hc = \varepsilon Sc$ (Roothaan–Hall $FC=SC\varepsilon$). Reduce to standard form with Cholesky $S=LL^T$: $\tilde H = L^{-1}HL^{-T}$, or Löwdin $S^{-1/2}$.
- **Min-max (Courant–Fischer)** theorem: basis of subspace methods (Davidson, Lanczos).
- **Singular Value Decomposition** $A=U\Sigma V^H$: rank, pseudo-inverse, low-rank approximations, SVD of tensors (DMRG, tensor decompositions, RI/density fitting compression).

### 1.5 Where they appear in chemistry

| Chemical problem | Linear algebra problem | Typical size / structure |
|---|---|---|
| Hartree–Fock / Kohn–Sham SCF | Generalized dense eigenproblem $FC=SC\varepsilon$ (lowest $N_{occ}$ out of $N_{basis}$) | $10^3$–$10^5$, dense (Gaussian) or sparse (real-space/PW/NAO) |
| CI, Davidson, FCI, CASCI | Lowest few eigenpairs of huge sparse/implicit symmetric matrix | $10^6$–$10^{12}$, matrix-free |
| Coupled cluster | Nonlinear equations solved by quasi-Newton + DIIS; EOM-CC: non-Hermitian eigenproblem | Tensor contractions |
| TDDFT / RPA / Casida | Non-Hermitian or structured eigenproblem, lowest excitations | Matrix-free iterative |
| Geometry/vibrations | Hessian diagonalization (dense symmetric) | $3N_{atoms}$ |
| PW-DFT (Quantum ESPRESSO, VASP) | Many lowest eigenpairs of large sparse $H$: Davidson, LOBPCG, RMM-DIIS, Chebyshev filtering | $10^4$–$10^7$ |
| Linear-scaling DFT | Density matrix purification, sparse matrix–matrix multiply (NTPoly, CP2K DBCSR) | Sparse |
| PDE (Poisson, PCM/COSMO, Poisson–Boltzmann) | Sparse SPD linear systems | $10^6$–$10^9$ |
| Density fitting | Cholesky of the metric, linear solve | Dense |
| Molecular dynamics (Particle Mesh Ewald, polarizable force fields) | Induced dipoles: SPD linear system via CG/PCG | Iterative |
| Machine learning potentials / kernel ridge regression | Dense SPD system, Cholesky | Dense |

---

## 2. Numerical Cost of Algorithms

| Operation (dense $n\times n$) | Flops | Note |
|---|---|---|
| Matrix–vector | $2n^2$ | memory bound |
| Matrix–matrix (GEMM) | $2n^3$ | compute bound, ideal for HPC |
| LU | $\tfrac23 n^3$ | |
| Cholesky | $\tfrac13 n^3$ | |
| QR (Householder) | $\tfrac43 n^3$ | |
| Symmetric eigensolve (all eigenpairs) | $\sim 9n^3$ | tridiagonalization $\tfrac43n^3$ is the bottleneck |
| Nonsymmetric eigensolve | $\sim 25n^3$ | |
| SVD | $\sim 4$–$22\,n^3$ | |

**Arithmetic intensity** (flops/byte) decides whether you are limited by memory or compute: see roofline (section 5).

---

## 3. Linear Systems $Ax=b$

### 3.1 Decision map

```mermaid
flowchart TD
    A[Ax = b] --> B{Dense or sparse?}
    B -->|Dense| C{Structure}
    C -->|SPD| C1[Cholesky]
    C -->|Symmetric indefinite| C2[LDL^T / Bunch-Kaufman]
    C -->|General| C3[LU with partial pivoting]
    C -->|Overdetermined / rank-deficient| C4[QR / SVD least squares]
    B -->|Sparse| D{Size / fill-in?}
    D -->|Moderate, 2D/3D PDE, need robustness| D1[Sparse direct: MUMPS, SuperLU, PARDISO, CHOLMOD]
    D -->|Huge or matrix-free| E{Symmetry}
    E -->|SPD| E1[CG + preconditioner]
    E -->|Symmetric indefinite| E2[MINRES / SYMMLQ]
    E -->|Nonsymmetric| E3[GMRES / BiCGStab + preconditioner]
```

### 3.2 Direct methods
1. **Triangular solves**: forward/back substitution, $O(n^2)$.
2. **Gaussian elimination = LU**: $PA=LU$. Partial pivoting for stability. Blocked/right-looking versions use GEMM (BLAS-3).
3. **Cholesky** $A=LL^T$ for SPD: half the cost, no pivoting. Also a test for positive definiteness.
4. **LDL$^T$ (Bunch–Kaufman)** for symmetric indefinite.
5. **QR (Householder, Givens, Gram–Schmidt/CGS2/MGS, TSQR)**: least squares $\min\|Ax-b\|_2$, orthogonalization.
6. **SVD / pseudo-inverse**: rank-deficient least squares, regularization (Tikhonov, truncated SVD).
7. **Sparse direct**: reorderings (AMD, COLAMD, nested dissection via METIS/ParMETIS/Scotch) to reduce **fill-in**; symbolic + numeric factorization; multifrontal (MUMPS, UMFPACK, PARDISO) vs supernodal (SuperLU, CHOLMOD) approaches. Memory is the constraint in 3D problems ($O(n^{4/3})$ fill, $O(n^2)$ flops).
8. **Low-rank / hierarchical direct solvers**: STRUMPACK (HSS/BLR), H-matrices, MUMPS BLR: approximate factorizations as preconditioners.
9. **Iterative refinement** (mixed precision): factor in low precision (FP32/FP16 on GPU tensor cores), refine residual in FP64. Used by MAGMA, cuSOLVER and HPL-AI/HPL-MxP.

### 3.3 Iterative methods
Work with only $y\leftarrow Av$ (matrix-free). Memory $O(n)$. Cost depends on spectrum.

**Stationary methods** (historical, now used as smoothers): Jacobi, Gauss–Seidel, SOR, SSOR.

**Krylov subspace methods**: search solution in $\mathcal{K}_k(A,r_0)=\text{span}\{r_0,Ar_0,\dots,A^{k-1}r_0\}$.

| Method | Matrix type | Key property |
|---|---|---|
| **CG** (Conjugate Gradient) | SPD | Short recurrences, minimizes energy norm; convergence $\sim\sqrt\kappa$ |
| **MINRES / SYMMLQ** | Symmetric indefinite | Short recurrences |
| **GMRES(m)** | General | Minimal residual; growing memory, restarts |
| **BiCGStab, QMR, TFQMR, CGS** | General | Short recurrences, irregular convergence |
| **LSQR / LSMR / CGLS** | Least squares | Based on $A^TA$ implicitly |
| **Flexible variants (FGMRES, FCG)** | Preconditioner varies | Inner iterations |
| **Block / recycled (GCRO-DR)** | Multiple RHS / sequences | Reuse Krylov info |
| **Pipelined / s-step / communication-avoiding** | any | Reduce global reductions at scale |

CG convergence: $\|e_k\|_A\le 2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^k\|e_0\|_A$. Convergence depends on clustering of eigenvalues, not just $\kappa$.

**Preconditioning**: solve $M^{-1}Ax=M^{-1}b$ where $M\approx A$ and $M^{-1}v$ is cheap. Often more important than the choice of Krylov method.
- Diagonal (Jacobi), block Jacobi
- Incomplete factorizations: ILU(k), ILUT, IC(0), ILUPACK
- Sparse approximate inverse (SPAI)
- Domain decomposition: additive Schwarz, FETI/BDDC
- **Multigrid**: geometric (GMG) and **algebraic (AMG)**: BoomerAMG (hypre), ML, GAMG (PETSc), AMGX (GPU); optimal $O(n)$ for elliptic problems
- Physics-based: for chemistry, kinetic-energy preconditioners in plane waves, Davidson diagonal preconditioner.

### 3.4 Direct vs iterative: practical rules
- Small to medium, many RHS, robustness needed: direct.
- Huge 3D, SPD, good preconditioner exists: iterative (CG + AMG).
- Direct solvers are also used as *preconditioners* for iterative ones (inner-outer).
- Always check the **residual** $\|b-Ax\|/\|b\|$ and not just iteration count.

---

## 4. Eigenvalue Problems

### 4.1 Decision map

```mermaid
flowchart TD
    A[Eigenproblem] --> B{Size and fraction wanted}
    B -->|Dense, n up to ~1e5, many or all eigenpairs| C[Dense direct solvers]
    B -->|Sparse or matrix-free, few eigenpairs| D[Iterative solvers]
    C --> C1{Symmetric?}
    C1 -->|Yes| C2[Tridiagonalize + QR / D&C / MRRR / bisection+inverse iteration; ELkkkPA, ScaLAPACK, EigenExa]
    C1 -->|No| C3[Hessenberg + QR algorithm / QZ for generalized]
    D --> D1{Which eigenvalues?}
    D1 -->|Extremal| D2[Lanczos, Davidson, LOBPCG, Krylov-Schur]
    D1 -->|Interior| D3[Shift-invert, Jacobi-Davidson, harmonic Ritz, FEAST / contour]
    D1 -->|Many in an interval| D4[Spectrum slicing, Chebyshev filtering, FEAST]
```

### 4.2 Dense methods
1. **Power iteration**: $x_{k+1}=Ax_k/\|Ax_k\|$ converges to dominant eigenvector, rate $|\lambda_2/\lambda_1|$. Foundation for everything else.
2. **Inverse iteration / shift-and-invert**: apply $(A-\sigma I)^{-1}$ to target eigenvalues near $\sigma$.
3. **Rayleigh quotient iteration**: cubic convergence for symmetric problems.
4. **Jacobi rotations**: slow, but highly accurate and parallel-friendly (one-sided Jacobi SVD).
5. **QR algorithm** (Francis): the standard. Steps: reduce to **Hessenberg** (general) or **tridiagonal** (symmetric), then iterate with shifts and deflation.
6. **Symmetric tridiagonal solvers**:
   - QR/QL implicit shifts (`syev`)
   - **Divide & Conquer** (`syevd`): fast, uses GEMM
   - **MRRR / MR³** (`syevr`): $O(n^2)$ for all eigenpairs
   - Bisection + inverse iteration (`syevx`): subset by index or interval
7. **Two-stage tridiagonalization** (dense → band → tridiagonal): far more BLAS-3 friendly. Used in ELPA2, PLASMA, MAGMA, recent LAPACK (`syevd_2stage`).
8. **Generalized** $Ax=\lambda Bx$: Cholesky reduction (`sygv`), QZ for nonsymmetric.
9. **SVD**: bidiagonalization + QR / D&C (`gesdd`), Jacobi (`gesvj`), randomized SVD for low rank.
10. **Non-symmetric**: `geev`, `gees` (Schur form); eigenvectors may be ill-conditioned, use Schur vectors when possible.

### 4.3 Sparse / iterative methods (a few eigenpairs)
- **Subspace (simultaneous) iteration** and Rayleigh–Ritz projection.
- **Lanczos** (symmetric): builds orthonormal Krylov basis with 3-term recurrence, tridiagonal projected matrix. Loses orthogonality, needs reorthogonalization or restart (thick-restart, implicit restart).
- **Arnoldi** (general): Hessenberg projection. **ARPACK** implements the implicitly restarted version. **Krylov–Schur** (SLEPc default) is more robust.
- **Davidson / Block Davidson**: expands subspace with preconditioned residual $t=(D-\theta I)^{-1}r$. Dominant method in quantum chemistry (CI, EOM-CC, TDDFT, PW-DFT). Requires diagonally dominant matrices.
- **Jacobi–Davidson**: solves a correction equation approximately, works for interior eigenvalues. PRIMME is a high-quality implementation.
- **LOBPCG**: locally optimal block preconditioned CG for extremal eigenpairs of SPD pencils. Very GPU-friendly, popular in PW-DFT and electronic structure.
- **Chebyshev filtered subspace iteration (ChFSI)**: apply polynomial filter. Used in ChASE, SPARC, PARSEC, real-space codes. Scales well.
- **Contour integral methods**: FEAST, SS method, CIRR: eigenvalues inside a region via resolvents $(zI-A)^{-1}$; trivially parallel over contour points.
- **Spectrum slicing**: split interval across processes using $LDL^T$ inertia counts (Sylvester's law of inertia).
- **Randomized methods**: randomized SVD, Nyström.

### 4.4 Beyond diagonalization (electronic structure)
Avoiding eigensolves entirely when only the density matrix $P$ is needed:
- **Density-matrix purification** (McWeeny, Palser–Manolopoulos, SP2): sparse matrix polynomial iterations; linear-scaling for insulators.
- **Fermi operator expansion** (Chebyshev), **PEXSI** (pole expansion, selected inversion).
- **Direct minimization** (orbital rotations, Grassmann manifold optimization, Riemannian CG).
- **DIIS / Anderson mixing** for SCF convergence: itself a small linear least-squares problem.

### 4.5 Which eigenvalue method for me?

| Situation | Recommended |
|---|---|
| Gaussian-basis SCF, $n<30{,}000$, 1 node | Dense `dsygvd` (LAPACK/MKL), GPU: cuSOLVER/MAGMA |
| Gaussian-basis SCF, larger, many nodes | ELPA (ELSI interface), ScaLAPACK `pdsygvx`, SLATE, EigenExa |
| Few lowest roots of CI / TDDFT, matrix-free | Block Davidson (own code) or PRIMME / SLEPc |
| Plane-wave DFT | Davidson, LOBPCG, RMM-DIIS, Chebyshev filtering |
| Large sparse real-space/NAO Hamiltonian | ChASE, PEXSI, NTPoly, SLEPc (Krylov–Schur / shift-invert) |
| Non-Hermitian (EOM-CC, RPA) | Non-symmetric Davidson, Arnoldi / Krylov–Schur |
| Hessian / normal modes | Dense `dsyevd` |
| Interior eigenvalues | Shift-invert with sparse direct (MUMPS), FEAST, Jacobi–Davidson |

---

## 5. HPC Fundamentals

### 5.1 Why algorithms look the way they do
- **Memory wall**: moving data costs far more than a flop. Algorithms are redesigned to maximize reuse in cache.
- **Roofline model**: attainable performance $=\min(P_{peak},\ I\cdot B_{mem})$, with arithmetic intensity $I$ in flop/byte.
  - BLAS-1 (axpy, dot) and BLAS-2 (gemv, SpMV): memory bound.
  - BLAS-3 (gemm): compute bound. **Blocked algorithms recast everything in terms of GEMM.**
- **Sparse matrix–vector** (CSR, ELL, SELL-C-σ, BSR) is memory bound: bandwidth decides speed.

### 5.2 BLAS / LAPACK layering
- **BLAS 1/2/3**: vector, matrix–vector, matrix–matrix primitives (`daxpy`, `dgemv`, `dgemm`, `dsyrk`, `dtrsm`).
- **LAPACK**: factorizations and eigensolvers on top of BLAS (`dgesv`, `dposv`, `dgeqrf`, `dsyevd`, `dgesdd`).
- Interfaces: Fortran, **CBLAS/LAPACKE**, and new batched/standardized (e.g., BLAS-like extensions, `std::linalg` in C++26).
- Naming: `d` double, `s` single, `z` complex double, `c` complex single; `ge` general, `sy`/`he` symmetric/Hermitian, `po` SPD, `tr` triangular.

### 5.3 Parallelism levels
1. **SIMD/vectorization** (AVX2, AVX-512, NEON, SVE).
2. **Shared memory threading**: OpenMP, pthreads, TBB. Beware of oversubscription (set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`).
3. **Distributed memory**: MPI. Data distribution matters:
   - **2D block-cyclic** distribution (ScaLAPACK, ELPA, SLATE): load balance for factorizations.
   - Sparse: row partitioning, graph partitioning (METIS).
4. **Accelerators**: CUDA (NVIDIA), ROCm/HIP (AMD), SYCL/oneAPI (Intel). Host-device transfers are the bottleneck; keep data on GPU.
5. **Task-based runtimes**: StarPU, PaRSEC, OpenMP tasks, Legion, HPX: PLASMA, DPLASMA, Chameleon, SLATE.
6. **Performance portability layers**: Kokkos, RAJA, SYCL, OpenMP offload.

### 5.4 Modern algorithmic themes
- **Communication-avoiding** (CA-LU, TSQR, CA-GMRES): reduce messages and data movement.
- **Mixed precision** (FP64+FP32+FP16/BF16/FP8 tensor cores): iterative refinement, Ozaki-scheme emulation of FP64 GEMM using integer/low-precision units.
- **Batched small matrices** (cuBLAS batched, MAGMA batched, LIBXSMM): many small problems (chemistry blocks).
- **Low-rank/hierarchical compression**: BLR, HSS, $\mathcal{H}^2$.
- **Randomized numerical linear algebra** (RandNLA): sketching, randomized SVD, sketched least squares.
- **Reproducibility**: ReproBLAS, deterministic reductions.
- **Exascale co-design**: ECP (Exascale Computing Project) libraries: SLATE, Ginkgo, hypre, PETSc, Trilinos, STRUMPACK, SuperLU_DIST, heFFTe, xSDK ecosystem.

### 5.5 Scaling metrics
- **Strong scaling**: fixed problem, more cores (Amdahl). **Weak scaling**: problem grows with cores (Gustafson).
- Efficiency $E=T_1/(pT_p)$. Dense eigensolvers usually stop strong scaling at a few thousand cores for $n\sim 10^5$.

---

## 6. State of the Art: HPC Libraries (as of ~2025; verify versions)

### 6.1 Dense kernels and LAPACK-level (single node, multicore, GPU)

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

### 6.2 Dense distributed eigensolvers (key for electronic structure)

| Library | Key point |
|---|---|
| **ScaLAPACK** (`pdsyevd`, `pdsyevr`, `pdsygvx`) | Classic distributed LAPACK on top of BLACS/MPI, 2D block-cyclic. Mature but aging, weak on GPUs, poor scaling for eigenproblems |
| **ELPA** | Dedicated dense Hermitian (generalized) eigensolver; one-stage and two-stage (ELPA2); AVX/AVX-512, NVIDIA/AMD/Intel GPU kernels. Standard in FHI-aims, CP2K, Quantum ESPRESSO, SIESTA, CASTEP, GPAW (via ELSI), etc. Typically several times faster than ScaLAPACK at scale |
| **EigenExa** | RIKEN, Fugaku: tridiagonalization to pentadiagonalization, extreme scale |
| **SLATE** | `heev`, `hegv` in a modern C++ design |
| **MAGMA** `magma_dsyevd_m/gpu`, **cuSOLVERMp** `syevd` | GPU dense eigensolvers |
| **DLA-Future / DLA-interface** (CSCS) | HPX-based task approach for GPU-accelerated eigensolvers on Alps/CSCS |
| **ELSI** | Unified interface to ELPA, EigenExa, SLEPc-SIPs, NTPoly, PEXSI, OMM, MAGMA: for electronic structure codes |

### 6.3 Sparse linear algebra frameworks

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

### 6.4 Sparse eigen-specific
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

### 6.5 Tensor / chemistry-oriented
- **TiledArray, ExaTENSOR, CTF (Cyclops Tensor Framework), TAMM (NWChemEx), cuTENSOR, TBLIS, libtensor, ITensor, TensorNetwork libraries**: tensor contractions mapped to GEMM; used by CC, DMRG.
- **ELSI, libint, libcint, libxc, GauXC**: integrals and XC with chemistry flavour.
- **DBCSR, NTPoly, PEXSI**: linear scaling DFT.

### 6.6 High-level environments
- **Python**: NumPy/SciPy (`scipy.linalg`, `scipy.sparse.linalg`, `eigh`, `eigsh`, `cg`, `gmres`), **CuPy** (GPU), **JAX**/**PyTorch** (autodiff + GPU linear algebra), **mpi4py**, **petsc4py/slepc4py**, **Dask**.
- **Julia**: built-in `LinearAlgebra`, `IterativeSolvers.jl`, `KrylovKit.jl`, `ArnoldiMethod.jl`, `PETSc.jl`, `MPI.jl`.
- **Fortran/C++**: direct LAPACK/BLAS calls, or Eigen/Armadillo.
- **MATLAB/Octave**: prototyping.

### 6.7 What to use: quick guide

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

### 6.8 Trends to keep an eye on
- GPU-first design (cuSOLVERMp, SLATE, DLA-Future, rocSOLVER); NVIDIA Grace Hopper/Blackwell, AMD MI300, Intel Aurora (PVC).
- Mixed precision and emulated FP64 via tensor cores (Ozaki scheme).
- Randomized LAPACK (RandLAPACK).
- Performance portability (Kokkos, SYCL, OpenMP offload) and C++ standardization (`std::linalg`).
- Batched and tile-based task runtimes.
- Machine-learning-oriented preconditioners and data-driven eigensolver initial guesses (research).

---

## 7. Study Plan

### 7.1 Weeks / modules (self-paced)
1. **Math basics**: vector spaces, matrix algebra, norms, eigenvalues, SVD.
   - Book: *Linear Algebra and Its Applications*, Strang; or Strang's MIT 18.06 lectures (free). 3Blue1Brown "Essence of Linear Algebra" for intuition.
2. **Numerical LA core**: LU, QR, Cholesky, conditioning, floating point.
   - Book: *Numerical Linear Algebra*, Trefethen & Bau (the best single book). Lectures 1–23.
3. **Iterative methods**: Krylov, CG, GMRES, preconditioning.
   - Books: *Iterative Methods for Sparse Linear Systems*, Saad (free PDF); Trefethen & Bau lectures 32–40.
4. **Eigenproblems**: QR algorithm, Lanczos, Arnoldi, Davidson.
   - Books: *Numerical Methods for Large Eigenvalue Problems*, Saad (free PDF); Demmel *Applied Numerical Linear Algebra*; Parlett *The Symmetric Eigenvalue Problem*; Templates for the Solution of Algebraic Eigenvalue Problems (Bai et al., free).
5. **HPC**: parallel programming and performance.
   - *Introduction to High Performance Computing for Scientists and Engineers* (Hager & Wellein); Victor Eijkhout *The Art of HPC* (free, volumes on scientific computing and parallel programming); *Matrix Computations*, Golub & Van Loan (reference).
   - Learn MPI (mpi4py), OpenMP, roofline.
6. **Libraries**: PETSc/SLEPc tutorials, ELPA user guide, SLATE docs, ELSI docs.
7. **Chemistry-focused**: Szabo & Ostlund *Modern Quantum Chemistry* (SCF as eigenproblem), Helgaker–Jørgensen–Olsen *Molecular Electronic-Structure Theory* (Davidson, DIIS, optimization), Martin *Electronic Structure*, Saad–Chelikowsky–Shontz "Numerical methods for electronic structure calculations" (SIAM Review 2010), Kresse–Furthmüller (VASP iterative diagonalization).
   - Reviews: ELSI papers (Yu et al., CPC 2018), ELPA papers (Marek et al., JPCM 2014; Kus et al. 2019), "Linear-scaling electronic structure methods" (Bowler & Miyazaki, Rep. Prog. Phys. 2012).

### 7.2 Hands-on exercises (Python first)

```python
import numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as spla, time

# 1. Solve a dense SPD system, compare methods and check conditioning
n = 2000
A = np.random.randn(n, n); A = A @ A.T + n*np.eye(n)
b = np.random.randn(n)
x = la.solve(A, b, assume_a='pos')            # Cholesky-based
print(np.linalg.cond(A), np.linalg.norm(A@x-b)/np.linalg.norm(b))

# 2. Cholesky reduction of generalized eigenproblem H c = e S c (mini-SCF step)
H = np.random.randn(n, n); H = (H+H.T)/2
S = A/np.linalg.norm(A, 2)*0.5 + 0.5*np.eye(n)   # SPD toy overlap
t = time.time(); e, C = la.eigh(H, S); print("eigh generalized", time.time()-t)
t = time.time(); e2 = la.eigh(H, S, subset_by_index=[0, 9])[0]; print("10 lowest", time.time()-t)

# 3. Sparse 2D Laplacian (Poisson), CG with and without preconditioner
m = 200
T = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(m, m))
L = sp.kron(sp.eye(m), T) + sp.kron(T, sp.eye(m))
L = L.tocsc(); rhs = np.ones(m*m)
res = []; x, info = spla.cg(L, rhs, callback=lambda xk: res.append(np.linalg.norm(rhs-L@xk)))
ilu = spla.spilu(L); M = spla.LinearOperator(L.shape, ilu.solve)
res_p = []; x, info = spla.cg(L, rhs, M=M, callback=lambda xk: res_p.append(np.linalg.norm(rhs-L@xk)))
print(len(res), len(res_p))

# 4. Lowest eigenpairs of a sparse symmetric matrix: Lanczos and LOBPCG
w, v = spla.eigsh(L, k=6, which='SA')                      # Lanczos (ARPACK)
w2, v2 = spla.eigsh(L, k=6, sigma=0, which='LM')           # shift-invert
X = np.random.randn(L.shape[0], 6)
w3, v3 = spla.lobpcg(L, X, largest=False, tol=1e-6, maxiter=500)
```

Progression of tasks:
1. Implement from scratch (NumPy): LU with pivoting, Cholesky, Householder QR, Gram–Schmidt vs MGS (observe loss of orthogonality).
2. Implement Jacobi, Gauss–Seidel, CG, GMRES. Plot convergence vs. condition number.
3. Implement power iteration, inverse iteration, Rayleigh quotient iteration, QR iteration, Lanczos (with and without reorthogonalization), then a **block Davidson** for a diagonally dominant matrix.
4. Mini-SCF: build H$_2$/HeH$^+$ Hartree–Fock with a tiny STO-3G basis (Szabo–Ostlund), solve $FC=SC\varepsilon$ with `scipy.linalg.eigh`, then replace with Löwdin/Cholesky manually.
5. Benchmarks: time `dgemm` (GFLOP/s) vs. matrix size and threads, compare with peak (roofline). Compare OpenBLAS vs MKL (`conda install mkl` vs `openblas`).
6. Sparse: Poisson with PETSc (`petsc4py`): CG + Jacobi vs CG + GAMG vs direct MUMPS; scaling with MPI ranks.
7. Eigen: SLEPc (`slepc4py`) Krylov–Schur, shift-invert, LOBPCG on the same Laplacian or a CI-like matrix.
8. Distributed dense: install ELPA (via ELSI or standalone) and compare with ScaLAPACK `pdsyevd` on a cluster node set; scaling plot.
9. GPU: CuPy `cupy.linalg.eigh`, `cupyx.scipy.sparse.linalg.cg`; compare with CPU.

### 7.3 Practical HPC tips
- Link against one optimized BLAS only; set threading variables; pin threads (`OMP_PROC_BIND`, `--cpu-bind`).
- Use `perf`, `likwid`, `Intel VTune`, `Nsight`, `rocprof`, TAU, Score-P for profiling.
- Validate against a reference solver at small size; test against residuals and orthogonality $\|Q^HQ-I\|$.
- Expect dense eigensolver to be memory bound by tridiagonalization; use two-stage variants.
- Check convergence thresholds relative to what physics needs (energy $10^{-8}$ Ha does not require eigenvectors to $10^{-14}$).
- Document software with a spack environment (`spack install petsc slepc elpa scalapack`), or use EasyBuild modules available on your cluster.

---

## 8. Cheat sheet: LAPACK routines

| Task | Routine |
|---|---|
| Solve general / SPD / sym. indefinite | `dgesv` / `dposv` / `dsysv` |
| Least squares | `dgels`, `dgelsd` (SVD-based) |
| Sym. eigen, all | `dsyev`, `dsyevd` (recommended), `dsyevr` |
| Sym. eigen, subset | `dsyevx`, `dsyevr` |
| Generalized sym. | `dsygv`, `dsygvd`, `dsygvx` |
| Nonsym. eigen | `dgeev`, `dgees` |
| Generalized nonsym. | `dggev` (QZ) |
| SVD | `dgesdd` (fast), `dgesvd`, `dgesvj` |
| Band / tridiagonal | `dgbsv`, `dgtsv`, `dstev`, `dstedc` |
| ScaLAPACK equivalents | prefix `p`: `pdgesv`, `pdpotrf`, `pdsyevd`, `pdsygvx` |

---

## 9. Glossary
- **BLR/HSS/H-matrix**: low-rank structured matrix formats.
- **Fill-in**: new nonzeros created during sparse factorization.
- **Krylov subspace**: span of $\{v, Av, A^2v,\dots\}$.
- **Ritz value/vector**: Rayleigh–Ritz approximation of eigenpair from a subspace.
- **Harmonic Ritz**: better for interior eigenvalues.
- **Deflation / locking**: removing converged eigenpairs.
- **DIIS**: Direct Inversion in Iterative Subspace (Pulay mixing), equivalent to GMRES-like acceleration.
- **2D block-cyclic**: data layout for dense distributed matrices.
- **Strong / weak scaling**: see 5.5.
