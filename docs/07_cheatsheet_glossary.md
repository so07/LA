# 7. Cheat Sheet and Glossary

Previous: [6. Study plan](06_study_plan.md) | [Index](../README.md)

## 7.1 LAPACK routines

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

## 7.2 Glossary
- **BLR/HSS/H-matrix**: low-rank structured matrix formats.
- **Fill-in**: new nonzeros created during sparse factorization.
- **Krylov subspace**: span of $\{v, Av, A^2v,\dots\}$.
- **Ritz value/vector**: Rayleigh–Ritz approximation of eigenpair from a subspace.
- **Harmonic Ritz**: better for interior eigenvalues.
- **Deflation / locking**: removing converged eigenpairs.
- **DIIS**: Direct Inversion in Iterative Subspace (Pulay mixing), equivalent to GMRES-like acceleration.
- **2D block-cyclic**: data layout for dense distributed matrices.
- **Strong / weak scaling**: see [4.5 Scaling metrics](04_hpc_fundamentals.md).

Previous: [6. Study plan](06_study_plan.md) | [Index](../README.md)
