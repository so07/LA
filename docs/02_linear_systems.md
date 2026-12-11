# 2. Linear Systems $Ax=b$

Previous: [1. Foundations](01_foundations.md) | [Index](../README.md) | Next: [3. Eigenproblems](03_eigenproblems.md)

## 2.1 Decision guide

**Dense matrix**
- SPD: Cholesky.
- Symmetric indefinite: $LDL^T$ (Bunch–Kaufman).
- General: LU with partial pivoting.
- Overdetermined or rank-deficient: QR or SVD (least squares).

**Sparse matrix**
- Moderate size (2D/3D PDE), robustness needed: sparse direct solver (MUMPS, SuperLU, PARDISO, CHOLMOD).
- Huge or matrix-free: iterative solver with a preconditioner.
  - SPD: CG.
  - Symmetric indefinite: MINRES / SYMMLQ.
  - Nonsymmetric: GMRES / BiCGStab.

## 2.2 Direct methods
1. **Triangular solves**: forward/back substitution, $O(n^2)$.
2. **Gaussian elimination = LU**: $PA=LU$. Partial pivoting for stability. Blocked/right-looking versions use GEMM (BLAS-3).
3. **Cholesky** $A=LL^T$ for SPD: half the cost, no pivoting. Also a test for positive definiteness.
4. **LDL$^T$ (Bunch–Kaufman)** for symmetric indefinite.
5. **QR (Householder, Givens, Gram–Schmidt/CGS2/MGS, TSQR)**: least squares $\min\|Ax-b\|_2$, orthogonalization.
6. **SVD / pseudo-inverse**: rank-deficient least squares, regularization (Tikhonov, truncated SVD).
7. **Sparse direct**: reorderings (AMD, COLAMD, nested dissection via METIS/ParMETIS/Scotch) to reduce **fill-in**; symbolic + numeric factorization; multifrontal (MUMPS, UMFPACK, PARDISO) vs supernodal (SuperLU, CHOLMOD) approaches. Memory is the constraint in 3D problems ($O(n^{4/3})$ fill, $O(n^2)$ flops).
8. **Low-rank / hierarchical direct solvers**: STRUMPACK (HSS/BLR), H-matrices, MUMPS BLR: approximate factorizations as preconditioners.
9. **Iterative refinement** (mixed precision): factor in low precision (FP32/FP16 on GPU tensor cores), refine residual in FP64. Used by MAGMA, cuSOLVER and HPL-AI/HPL-MxP.

## 2.3 Iterative methods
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

## 2.4 Direct vs iterative: practical rules
- Small to medium, many RHS, robustness needed: direct.
- Huge 3D, SPD, good preconditioner exists: iterative (CG + AMG).
- Direct solvers are also used as *preconditioners* for iterative ones (inner-outer).
- Always check the **residual** $\|b-Ax\|/\|b\|$ and not just iteration count.

Previous: [1. Foundations](01_foundations.md) | [Index](../README.md) | Next: [3. Eigenproblems](03_eigenproblems.md)
