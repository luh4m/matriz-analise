# import numpy as np
# from petsc4py import PETSc
# from scipy import sparse
# from slepc4py import SLEPc

# # 1 passo condicionamento e não normalidade

# # ==============================================================================
# # 1. CARREGAR MATRIZ ESPARSA E CRIAR MAT AIJ NO PETSc
# # ==============================================================================
# dados = np.load("M_6.npz", allow_pickle=True)
# shape = tuple(int(x) for x in dados["shape"])
# A_coo = sparse.coo_matrix((dados["data"], (dados["row"], dados["col"])), shape=shape)
# A_csr = A_coo.tocsr()

# n, m = A_csr.shape
# assert n == m, f"Matriz nao e quadrada: {n}x{m}"

# A = PETSc.Mat().createAIJ(size=(n, n), csr=(A_csr.indptr, A_csr.indices, A_csr.data))
# A.assemblyBegin()
# A.assemblyEnd()

# # ==============================================================================
# # 2. CONDICIONAMENTO VIA SLEPc SVD (sigma_max / sigma_min)
# # ==============================================================================


# def fazer_monitor_10(tag):
#   def monitor(svd, its, nconv, sigma, errest, *args):
#     if its % 10 == 0 or nconv >= 1:
#       s0 = sigma[0] if len(sigma) > 0 else float("nan")
#       e0 = errest[0] if len(errest) > 0 else float("nan")
#       PETSc.Sys.Print(
#           f"[{tag}] it={its} | nconv={nconv} | s0={s0:.3e} | err0={e0:.3e}"
#       )

#   return monitor


# def estimar_condicionamento_svd(mat, tol=1e-6, max_it=500, usar_mumps=True):
#   # Maior valor singular
#   svd_max = SLEPc.SVD().create(comm=mat.getComm())
#   svd_max.setOperator(mat)
#   svd_max.setWhichSingularTriplets(SLEPc.SVD.Which.LARGEST)
#   svd_max.setDimensions(nsv=1)
#   svd_max.setTolerances(tol=tol, max_it=max_it)
#   svd_max.setFromOptions()
#   svd_max.setMonitor(fazer_monitor_10("SVD_MAX"))
#   svd_max.solve()
#   s_max = svd_max.getSingularTriplet(0) if svd_max.getConverged() >= 1 else np.nan
#   svd_max.cancelMonitor()
#   svd_max.destroy()

#   # Menor valor singular utilizando CYCLIC + Shift-and-Invert (SINVERT)
#   svd_min = SLEPc.SVD().create(comm=mat.getComm())
#   svd_min.setOperators(mat)
#   svd_min.setType(SLEPc.SVD.Type.CYCLIC)
#   svd_min.setWhichSingularTriplets(SLEPc.SVD.Which.SMALLEST)
#   svd_min.setDimensions(nsv=1)
#   svd_min.setTolerances(tol=tol, max_it=max_it)

#   # Construção explícita da matriz aumentada
#   svd_min.setCyclicExplicitMatrix(True)

#   # Configuração do eigensolver interno
#   eps = svd_min.getCyclicEPS()
#   eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
#   eps.setTarget(0.0)

#   # Transformação espectral Shift-and-Invert
#   st = eps.getST()
#   st.setType(SLEPc.ST.Type.SINVERT)
#   st.setShift(0.0)

#   # Solver linear interno
#   ksp = st.getKSP()
#   ksp.setType(PETSc.KSP.Type.PREONLY)

#   pc = ksp.getPC()
#   pc.setType(PETSc.PC.Type.LU)
#   if usar_mumps:
#     pc.setFactorSolverType("mumps")

#   # Configurações adicionais e monitoramento
#   svd_min.setFromOptions()
#   svd_min.setMonitor(fazer_monitor_10("SVD_MIN"))

#   # Resolução
#   svd_min.solve()

#   PETSc.Sys.Print(f"[SVD_MIN] Iteracoes: {svd_min.getIterationNumber()}")
#   PETSc.Sys.Print(f"[SVD_MIN] Motivo de parada: {svd_min.getConvergedReason()}")

#   s_min = svd_min.getSingularTriplet(0) if svd_min.getConverged() >= 1 else np.nan

#   svd_min.cancelMonitor()
#   svd_min.destroy()

#   kappa = (
#       (s_max / s_min)
#       if (np.isfinite(s_max) and np.isfinite(s_min) and s_min > 0)
#       else np.inf
#   )
#   return s_max, s_min, kappa


# s_max, s_min, kappa_A = estimar_condicionamento_svd(A)
# PETSc.Sys.Print(
#     f"Condicionamento de A: sigma_max={s_max:.3e}, sigma_min={s_min:.3e}, cond(A)={kappa_A:.3e}"
# )


import numpy as np
from petsc4py import PETSc
from scipy import sparse
from slepc4py import SLEPc

# 1 passo condicionamento e não normalidade

# ==============================================================================
# 1. CARREGAR MATRIZ ESPARSA E CRIAR MAT AIJ NO PETSc
# ==============================================================================
dados = np.load("M_6.npz", allow_pickle=True)
shape = tuple(int(x) for x in dados["shape"])
A_coo = sparse.coo_matrix((dados["data"], (dados["row"], dados["col"])), shape=shape)
A_csr = A_coo.tocsr()

n, m = A_csr.shape
assert n == m, f"Matriz nao e quadrada: {n}x{m}"

A = PETSc.Mat().createAIJ(size=(n, n), csr=(A_csr.indptr, A_csr.indices, A_csr.data))
A.assemblyBegin()
A.assemblyEnd()

# ==============================================================================
# 2. CONDICIONAMENTO VIA SLEPc SVD (sigma_max / sigma_min)
# ==============================================================================


def fazer_monitor_10(tag, cada_iteracao=False):
  def monitor(svd, its, nconv, sigma, errest, *args):
    if cada_iteracao or its % 10 == 0 or nconv >= 1:
      s0 = sigma[0] if len(sigma) > 0 else float("nan")
      e0 = errest[0] if len(errest) > 0 else float("nan")
      PETSc.Sys.Print(
          f"[{tag}] it={its} | nconv={nconv} | s0={s0:.3e} | err0={e0:.3e}"
      )

  return monitor


def monitor_eps(eps, its, nconv, eig, err, *args):
  e0 = eig[0] if len(eig) > 0 else float("nan")
  r0 = err[0] if len(err) > 0 else float("nan")
  PETSc.Sys.Print(f"[EPS] it={its} | nconv={nconv} | eig0={e0} | err0={r0:.3e}")


def monitor_ksp(ksp, its, rnorm):
  PETSc.Sys.Print(f"[KSP] it={its} | rnorm={rnorm:.3e}")


def estimar_condicionamento_svd(
    mat, tol=1e-6, max_it=500, usar_mumps=True, cada_iteracao=True
):
  # Maior valor singular
  svd_max = SLEPc.SVD().create(comm=mat.getComm())
  svd_max.setOperator(mat)
  svd_max.setWhichSingularTriplets(SLEPc.SVD.Which.LARGEST)
  svd_max.setDimensions(nsv=1)
  svd_max.setTolerances(tol=tol, max_it=max_it)
  svd_max.setFromOptions()
  svd_max.setMonitor(fazer_monitor_10("SVD_MAX", cada_iteracao=cada_iteracao))
  svd_max.solve()
  s_max = svd_max.getSingularTriplet(0) if svd_max.getConverged() >= 1 else np.nan
  svd_max.cancelMonitor()
  svd_max.destroy()

  # Menor valor singular utilizando CYCLIC + Shift-and-Invert (SINVERT)
  svd_min = SLEPc.SVD().create(comm=mat.getComm())
  svd_min.setOperators(mat)
  svd_min.setType(SLEPc.SVD.Type.CYCLIC)
  svd_min.setWhichSingularTriplets(SLEPc.SVD.Which.SMALLEST)
  svd_min.setDimensions(nsv=1)
  svd_min.setTolerances(tol=tol, max_it=max_it)

  # Construção explícita da matriz aumentada
  svd_min.setCyclicExplicitMatrix(True)

  # Configuração do eigensolver interno
  eps = svd_min.getCyclicEPS()
  eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
  eps.setTarget(0.0)
  eps.setMonitor(monitor_eps)

  # Transformação espectral Shift-and-Invert
  st = eps.getST()
  st.setType(SLEPc.ST.Type.SINVERT)
  st.setShift(0.0)

  # Solver linear interno
  ksp = st.getKSP()
  ksp.setType(PETSc.KSP.Type.PREONLY)
  if ksp.getType() != PETSc.KSP.Type.PREONLY:
    ksp.setMonitor(monitor_ksp)

  pc = ksp.getPC()
  pc.setType(PETSc.PC.Type.LU)
  if usar_mumps:
    pc.setFactorSolverType("mumps")

  # Configurações adicionais e monitoramento
  svd_min.setFromOptions()
  svd_min.setMonitor(fazer_monitor_10("SVD_MIN", cada_iteracao=cada_iteracao))

  # Resolução
  svd_min.solve()

  PETSc.Sys.Print(f"[SVD_MIN] Iteracoes: {svd_min.getIterationNumber()}")
  PETSc.Sys.Print(f"[SVD_MIN] Motivo de parada: {svd_min.getConvergedReason()}")

  s_min = svd_min.getSingularTriplet(0) if svd_min.getConverged() >= 1 else np.nan

  eps.cancelMonitor()
  if ksp.getType() != PETSc.KSP.Type.PREONLY:
    ksp.cancelMonitor()
  svd_min.cancelMonitor()
  svd_min.destroy()

  kappa = (
      (s_max / s_min)
      if (np.isfinite(s_max) and np.isfinite(s_min) and s_min > 0)
      else np.inf
  )
  return s_max, s_min, kappa


s_max, s_min, kappa_A = estimar_condicionamento_svd(A)
PETSc.Sys.Print(
    f"Condicionamento de A: sigma_max={s_max:.3e}, sigma_min={s_min:.3e}, cond(A)={kappa_A:.3e}"
)