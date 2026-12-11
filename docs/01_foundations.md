# 1. Foundations

[Index](../README.md) | Next: [2. Linear systems](02_linear_systems.md)

## 1.1 Special matrices
They determine which algorithm applies:
- Symmetric/Hermitian $A=A^H$ (real eigenvalues, orthogonal eigenvectors). Most of chemistry.
- Symmetric positive definite (SPD): $x^HAx>0$. Overlap $S$ is SPD. Enables Cholesky and CG.
- Orthogonal/unitary, diagonal, triangular, banded, sparse, Toeplitz.
- Normal, non-normal (non-Hermitian: coupled cluster Jacobian, TDDFT/RPA, Liouvillian).

## 1.2 Matrix factorizations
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
- **HPC**: blocked algorithms spend most flops in GEMM (BLAS-3), so factorizations run near peak. See [4. HPC fundamentals](04_hpc_fundamentals.md).

**Quick choice**
- General square system: LU with partial pivoting.
- SPD system: Cholesky.
- Overdetermined, or rank-deficient least squares: QR, or SVD.
- Rank, compression, ill-conditioning: SVD.
- Eigenvalues: eigendecomposition or Schur.

Uses in detail: [2. Linear systems](02_linear_systems.md) (LU, Cholesky, QR) and [3. Eigenproblems](03_eigenproblems.md) (eigendecomposition, SVD).

## 1.3 Linear systems
$$Ax=b,\qquad A\in\mathbb{R}^{n\times n},\ x,b\in\mathbb{R}^n$$
- **Never compute $A^{-1}$ explicitly**: it costs more and is less accurate than solving $Ax=b$ directly. Even $x=A^{-1}b$ is written but computed through a factorization.
- **Triangular systems** are trivial to solve ($O(n^2)$ by substitution). Direct methods reduce a general system to triangular ones ($A=LU$, $A=LL^T$, $A=QR$).
- **Direct vs iterative**: direct methods give the exact answer (up to rounding) in a finite number of steps; iterative methods build a sequence $x_0,x_1,\dots\to x$ using only products $Av$, which suits huge sparse or matrix-free problems.
- **Many right-hand sides**: $AX=B$ with $X,B\in\mathbb{R}^{n\times k}$. Factor once, then solve cheaply for each column.
- **Link with eigenproblems**: $A$ is singular exactly when $0$ is an eigenvalue. Shift-and-invert eigensolvers solve a system $(A-\sigma I)y=v$ at each step.

## 1.4 Eigenvalues and eigenvectors
$$Ax=\lambda x$$
- **Spectral theorem**: Hermitian $A = Q\Lambda Q^H$, $Q$ unitary, $\Lambda$ real diagonal.
- **Generalized problem** (non-orthogonal basis): $Hc = \varepsilon Sc$ (Roothaan–Hall $FC=SC\varepsilon$). Reduce to standard form with Cholesky $S=LL^T$: $\tilde H = L^{-1}HL^{-T}$, or Löwdin $S^{-1/2}$.
- **Min-max (Courant–Fischer)** theorem: basis of subspace methods (Davidson, Lanczos).
- **Singular Value Decomposition** $A=U\Sigma V^H$: rank, pseudo-inverse, low-rank approximations, SVD of tensors (DMRG, tensor decompositions, RI/density fitting compression).

## 1.5 Where they appear in chemistry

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

## 1.6 Numerical cost of algorithms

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

**Arithmetic intensity** (flops/byte) decides whether you are limited by memory or compute: see the roofline model in [4. HPC fundamentals](04_hpc_fundamentals.md).

[Index](../README.md) | Next: [2. Linear systems](02_linear_systems.md)
