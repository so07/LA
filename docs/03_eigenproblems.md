# 3. Eigenvalue Problems

Previous: [2. Linear systems](02_linear_systems.md) | [Index](../README.md) | Next: [4. HPC fundamentals](04_hpc_fundamentals.md)

## 3.1 Decision guide

**Dense matrix, $n$ up to ~$10^5$, many or all eigenpairs**
- Symmetric: tridiagonalization + QR / divide & conquer / MRRR / bisection + inverse iteration. Libraries: LAPACK, ELPA, ScaLAPACK, EigenExa.
- Nonsymmetric: Hessenberg reduction + QR algorithm (QZ for generalized problems).

**Sparse or matrix-free, few eigenpairs**
- Extremal eigenvalues: Lanczos, Davidson, LOBPCG, Krylov–Schur.
- Interior eigenvalues: shift-and-invert, Jacobi–Davidson, harmonic Ritz, FEAST / contour integration.
- Many eigenvalues in an interval: spectrum slicing, Chebyshev filtering, FEAST.

## 3.2 Dense methods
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

## 3.3 Sparse / iterative methods (a few eigenpairs)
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

## 3.4 Beyond diagonalization (electronic structure)
Avoiding eigensolves entirely when only the density matrix $P$ is needed:
- **Density-matrix purification** (McWeeny, Palser–Manolopoulos, SP2): sparse matrix polynomial iterations; linear-scaling for insulators.
- **Fermi operator expansion** (Chebyshev), **PEXSI** (pole expansion, selected inversion).
- **Direct minimization** (orbital rotations, Grassmann manifold optimization, Riemannian CG).
- **DIIS / Anderson mixing** for SCF convergence: itself a small linear least-squares problem.

## 3.5 Which eigenvalue method for me?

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

Previous: [2. Linear systems](02_linear_systems.md) | [Index](../README.md) | Next: [4. HPC fundamentals](04_hpc_fundamentals.md)
