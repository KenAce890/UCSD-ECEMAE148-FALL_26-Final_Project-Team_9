"""
MPC for the car in track coordinates (a QP solved by OSQP every planner cycle).

Along a reference path (stations k = 0..N, every ds meters, path curvature kappa_k):
    e_y   = how far left of the path the car's rear axle is
    e_psi = the car's heading minus the path's heading
    u     = the car's curvature = tan(steering) / wheelbase      (kinematic bicycle, rear axle)
Linearized (small angles), per ds of travel:
    e_y[k+1]   = e_y[k] + ds * e_psi[k]
    e_psi[k+1] = e_psi[k] + ds * (u[k] - kappa[k])
Minimize   sum q_y (e_y - y_ref)^2 + q_psi e_psi^2 + r_u u^2 + r_du (u[k] - u[k-1])^2 + w_slack * slack
subject to lb[k] - slack[k] <= e_y[k] <= ub[k] + slack[k]   (free space left/right: walls, obstacles, car width)
           |u| <= u_max (steering limit), |u[k] - u[k-1]| <= du_max (steering speed), slack >= 0
The model is the same every cycle (kappa only moves the constraint bounds), so the matrices are built once
and each cycle only updates bounds and targets: ~1-3 ms.
"""
import numpy as np
import osqp
from scipy import sparse


class SpatialMPC:
    def __init__(self, n=25, ds=0.1, u_max=1.0, q_y=1.0, q_psi=0.3, r_u=0.02, r_du=2.0, q_term=5.0,
                 w_slack=2000.0, w_slack_lin=50.0):
        self.n, self.ds, self.u_max = n, ds, u_max
        N = n
        self.iy, self.ip, self.iu, self.isl = 0, N + 1, 2 * (N + 1), 2 * (N + 1) + N
        nv = 3 * (N + 1) + N
        self.nv = nv
        self.q_y = np.full(N + 1, q_y)
        self.q_y[0] = 0.0
        self.q_y[-1] *= q_term
        self.w_du = r_du              # weight (self.r_du below is a constraint row)
        self.w_slack_lin = w_slack_lin

        P = sparse.lil_matrix((nv, nv))
        for k in range(N + 1):
            P[self.iy + k, self.iy + k] = 2 * self.q_y[k]
            P[self.ip + k, self.ip + k] = 2 * q_psi
            P[self.isl + k, self.isl + k] = 2 * w_slack
        for k in range(N):
            P[self.iu + k, self.iu + k] = 2 * r_u + 2 * r_du * (2 if 0 < k < N - 1 else 1)
            if k > 0:
                P[self.iu + k, self.iu + k - 1] = -2 * r_du
                P[self.iu + k - 1, self.iu + k] = -2 * r_du
        P[self.iu, self.iu] += 2 * r_du * (1 if N > 1 else 0)     # u[0] - u_prev term
        self.P = sparse.triu(P.tocsc(), format="csc")

        rows = []
        A = sparse.lil_matrix((2 * N + 2 + 2 * (N + 1) + N + N + (N + 1), nv))
        r = 0
        for k in range(N):                         # dynamics
            A[r, self.iy + k + 1], A[r, self.iy + k], A[r, self.ip + k] = 1, -1, -ds
            A[r + 1, self.ip + k + 1], A[r + 1, self.ip + k], A[r + 1, self.iu + k] = 1, -1, -ds
            r += 2
        A[r, self.iy], A[r + 1, self.ip] = 1, 1    # initial state
        self.r_init = r
        r += 2
        self.r_lb = r                              # e_y + slack >= lb
        for k in range(N + 1):
            A[r, self.iy + k], A[r, self.isl + k] = 1, 1
            r += 1
        self.r_ub = r                              # e_y - slack <= ub
        for k in range(N + 1):
            A[r, self.iy + k], A[r, self.isl + k] = 1, -1
            r += 1
        self.r_u = r                               # |u| <= u_max
        for k in range(N):
            A[r, self.iu + k] = 1
            r += 1
        self.r_du = r                              # u[0] - u_prev, u[k] - u[k-1]
        A[r, self.iu] = 1
        r += 1
        for k in range(1, N):
            A[r, self.iu + k], A[r, self.iu + k - 1] = 1, -1
            r += 1
        self.r_sl = r                              # slack >= 0
        for k in range(N + 1):
            A[r, self.isl + k] = 1
            r += 1
        del rows
        self.A = A.tocsc()
        self.l = np.zeros(r)
        self.u = np.zeros(r)
        self.q = np.zeros(nv)
        self.solver = osqp.OSQP()
        self.solver.setup(P=self.P, q=self.q, A=self.A, l=self.l, u=self.u, verbose=False, warm_start=True,
                          polish=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=4000)

    def solve(self, e_y0, e_psi0, kappa, y_ref, lb, ub, u_prev=0.0, du_max=0.3):
        """kappa: N path curvatures; y_ref, lb, ub: N+1 values. Returns (u[N], e_y[N+1], ok)."""
        N, ds = self.n, self.ds
        l, u, q = self.l, self.u, self.q
        for k in range(N):
            l[2 * k] = u[2 * k] = 0.0
            l[2 * k + 1] = u[2 * k + 1] = -ds * kappa[k]
        l[self.r_init] = u[self.r_init] = e_y0
        l[self.r_init + 1] = u[self.r_init + 1] = e_psi0
        l[self.r_lb:self.r_lb + N + 1], u[self.r_lb:self.r_lb + N + 1] = lb, np.inf
        l[self.r_ub:self.r_ub + N + 1], u[self.r_ub:self.r_ub + N + 1] = -np.inf, ub
        l[self.r_u:self.r_u + N], u[self.r_u:self.r_u + N] = -self.u_max, self.u_max
        l[self.r_du], u[self.r_du] = u_prev - du_max, u_prev + du_max
        l[self.r_du + 1:self.r_du + N], u[self.r_du + 1:self.r_du + N] = -du_max, du_max
        l[self.r_sl:self.r_sl + N + 1], u[self.r_sl:self.r_sl + N + 1] = 0.0, np.inf
        q[:] = 0.0
        q[self.iy:self.iy + N + 1] = -2 * self.q_y * np.asarray(y_ref)
        q[self.iu] = -2 * self.w_du * u_prev
        q[self.isl:self.isl + N + 1] = self.w_slack_lin
        self.solver.update(q=q, l=l, u=u)
        res = self.solver.solve()
        ok = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
        if not ok:
            return None, None, False
        x = res.x
        return x[self.iu:self.iu + N], x[self.iy:self.iy + N + 1], True
