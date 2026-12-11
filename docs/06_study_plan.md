# 6. Study Plan

Previous: [5. HPC libraries](05_hpc_libraries.md) | [Index](../README.md) | Next: [7. Cheat sheet and glossary](07_cheatsheet_glossary.md)

## 6.1 Weeks / modules (self-paced)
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

## 6.2 Hands-on exercises (Python first)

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

## 6.3 Practical HPC tips
- Link against one optimized BLAS only; set threading variables; pin threads (`OMP_PROC_BIND`, `--cpu-bind`).
- Use `perf`, `likwid`, `Intel VTune`, `Nsight`, `rocprof`, TAU, Score-P for profiling.
- Validate against a reference solver at small size; test against residuals and orthogonality $\|Q^HQ-I\|$.
- Expect dense eigensolver to be memory bound by tridiagonalization; use two-stage variants.
- Check convergence thresholds relative to what physics needs (energy $10^{-8}$ Ha does not require eigenvectors to $10^{-14}$).
- Document software with a spack environment (`spack install petsc slepc elpa scalapack`), or use EasyBuild modules available on your cluster.

Previous: [5. HPC libraries](05_hpc_libraries.md) | [Index](../README.md) | Next: [7. Cheat sheet and glossary](07_cheatsheet_glossary.md)
