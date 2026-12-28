import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
import tqdm
import time
from pulp import LpProblem, LpMaximize, LpVariable, lpSum, LpInteger, PULP_CBC_CMD, LpMinimize


def benchmark(samples, timeLimit=15):
    
    r, a, b = samples
    T = len(r)
    m = a.shape[1]
    
    prob = LpProblem("OR_benchmark", LpMaximize)
    
    xs = [LpVariable(f'x{i}', lowBound=0, upBound=1, cat=LpInteger) for i in range(T)]
    t = time.time()
    prob += lpSum(r[t] * xs[t] for t in range(T))
        
    for w in range(T):
        for i in range(m):
            prob += (
                lpSum(a[t][i] * xs[t] for t in range(w+1)) 
                <= 
                b[:w+1, i].sum()
            )

    print("start in {}s".format(time.time() - t))
    prob.solve(PULP_CBC_CMD(msg=True, timeLimit=timeLimit, threads=1))
    
    return prob.objective.value()


def benchmark_relaxed(samples, timeLimit=15):
    
    r, a, b = samples
    T = len(r)
    m = a.shape[1]
    
    prob = LpProblem("OR_benchmark", LpMaximize)
    
    # xs = [LpVariable(f'x{i}', lowBound=0, upBound=1, cat=LpInteger) for i in range(T)]
    xs = [LpVariable(f'x{i}', lowBound=0, upBound=1) for i in range(T)]
    
    prob += lpSum(r[t] * xs[t] for t in range(T))
    
    for i in range(m):
        prob += (
            lpSum(a[t][i] * xs[t] for t in range(T)) 
            <= 
            b[:, i].sum()
        )

    prob.solve(PULP_CBC_CMD(msg=False, timeLimit=timeLimit, threads=1))
    
    return prob.objective.value()


def _solve_lp_by_pulp(samples, bb, N, timeLimitPulp=15):
    
    r, a, b = samples
    m = a.shape[1]
    
    ps = [LpVariable(f'p{k}', lowBound=0) for k in range(m)]  
    ss = [LpVariable(f's{k}', lowBound=0) for k in range(N)]   

    prob = LpProblem("prev_algorithm", LpMinimize)
    
    prob += lpSum(ps[k] * bb[k] for k in range(m)) + lpSum(ss[k] / N for k in range(N))
        
    for t in range(N):
        prob += (ss[t] >= r[t] - lpSum(ps[k] * a[t][k] for k in range(m)))

    prob.solve(PULP_CBC_CMD(msg=False, timeLimit=timeLimitPulp, threads=1))
    
    p = np.array([ps[k].varValue for k in range(m)])
    
    # print(prob.solutionCpuTime, N, m, p)
    
    return p

def _solve_lp_by_gd(samples, bb, N, 
                    timeLimitGd=3, maxEpochGd=1e6, epsGd=1e-6, lrGd=1e-3):
    
    r, a, b = samples
    m = a.shape[1]
    
    rN = r[:N]
    aN = a[:N, :]
    
    p = np.zeros((m, ))
    
    eps = epsGd
    lr = lrGd
    epoch = int(maxEpochGd)
    
    p_zero_cnt = 0
    
    t = time.time()
    if N > 0:
        for _ in range(epoch):
            mask = (rN > (aN @ p)).astype(a.dtype)
            g = bb - np.dot(mask, aN) / N
            p = np.maximum(p - lr * g, 0)
            
            if time.time() - t > timeLimitGd or (np.linalg.norm(g[p > 0]) < eps and len(g[p > 0]) > 0):
                break
            
            p_zero = int(np.all(p <= 0))
            p_zero_cnt = (p_zero_cnt + p_zero) * p_zero
            
            if p_zero_cnt >= 10:
                break
            
    else:
        for _ in range(epoch):
            g = bb
            p = np.maximum(p - lr * g, 0)
            
            if time.time() - t > timeLimitGd or (np.linalg.norm(g[p > 0]) < eps and len(g[p > 0]) > 0):
                break
            
            p_zero = int(np.all(p <= 0))
            p_zero_cnt = (p_zero_cnt + p_zero) * p_zero
            
            if p_zero_cnt >= 10:
                break
    
    # print(time.time() - t, N, m, p, g, _)
    return p

def _solve_lp_by_auto(samples, bb, N, 
                      timeLimitPulp=15, 
                      timeLimitGd=3, maxEpochGd=1e6, epsGd=1e-6, lrGd=1e-3):
    
    r, a, b = samples
    m = a.shape[1]
    
    if m * N < 60000:
        return _solve_lp_by_pulp(samples, bb, N, timeLimitPulp=timeLimitPulp)
    else:
        return _solve_lp_by_gd(samples, bb, N, timeLimitGd=timeLimitGd, 
                               maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)


def prev_algorithm(samples,
                   solver="pulp",
                   timeLimitPulp=15, 
                   timeLimitGd=3, maxEpochGd=1e6, epsGd=1e-6, lrGd=1e-3):
    
    r, a, b = samples
    T = len(r)
    m = a.shape[1]
    
    H = T//2
    N = int(np.floor(np.log2(H)))
    M = int(np.floor(np.log2(T - 2 ** N)))
    
    R_prime = 0
    l = np.zeros((T+1, m))
    l_prime = np.zeros((T+1, m))
    
    for j in range(m):
        l_prime[0, j] = b[:, j].sum()

    cnt_not_filled = 0

    for i in range(N + M):
        # e.g.i=0, Ti=1, Ti1=2, using samples[0]
        # e.g.i=1, Ti=2, Ti1=4, using samples[1] and samples[2]
        
        Ti = 2 ** i if i <= N else T + 2 - 2 ** (M - (i - N))
        Ti1 = 2 ** (i + 1) if (i + 1) <= N else T + 2 - 2 ** (M - (i - N + 1))
        
        bb = l_prime[Ti-1, :] / (T - Ti + 1)
        
        if solver == "pulp":
            p = _solve_lp_by_pulp(samples, bb, Ti-1, timeLimitPulp=timeLimitPulp)
        elif solver == "gd":
            p = _solve_lp_by_gd(samples, bb, Ti-1, timeLimitGd=timeLimitGd, 
                               maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
        elif solver == "auto":
            p = _solve_lp_by_auto(samples, bb, Ti-1, 
                                  timeLimitPulp=timeLimitPulp, 
                                  timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
        else:
            raise ValueError(f"Unknown solver: {solver}")
        
        for t in range(Ti, Ti1):
            
            xt = int(np.all(l[t-1, :] >= a[t-1, :]) and (r[t-1] > np.dot(a[t-1, :], p)))
            
            cnt_not_filled += int((not np.all(l[t-1, :] >= a[t-1, :])) and (r[t-1] > np.dot(a[t-1, :], p)))
            
            l[t, :] = l[t-1, :] - a[t-1, :] * xt + b[t-1, :]
            l_prime[t, :] = l_prime[t-1, :] - a[t-1, :] * xt
            
            R_prime += r[t-1] * xt
    
    return R_prime, cnt_not_filled, l


def ourAlgorithm_part1(samples, EB, C5=1.3, Q1=1,
                       solver="pulp",
                       timeLimitPulp=15, 
                       timeLimitGd=3, maxEpochGd=1e6, epsGd=1e-6, lrGd=1e-3):

    r, a, b = samples
    T = len(r)
    m = a.shape[1]
    
    H = T//2
    l = np.zeros((H+1, m))
    R = 0
    
    NV = int(np.floor(np.log(H) / np.log(C5)))
    V = np.zeros((NV + 1), dtype=int)
    for w in range(NV):
        V[w] = int(np.floor(C5 ** (w)))
    V[NV] = H + 1
    # print(V)
    
    # TODO: adjust V automatically
    # V = []
    # for w in range(NV//4*3):
    #     V.append(C5 ** (w))
    # while V[-1] * 1.1 <= H:
    #     V.append(V[-1] * 1.1)
    # V.append(H+1)
    # NV = len(V) - 1
    # V = np.array(list(map(lambda x: int(np.floor(x)), V)))
    # print(V)
    
    # another ways to avoid V[w] == V[w+1]
    # TODO:
    for w in range(NV):
        if w > 0 and V[w] <= V[w-1]:
            V[w] = V[w-1] + 1
    while V[-1] > H + 1:
        V = V[:-1]
    NV = len(V) - 1
    # print(V)
    
    for t in range(V[0]-1):
        l[t+1, :] = l[t, :] + b[t, :]
    
    cnt_not_filled = 0
    
    for w in range(NV):
        
        if V[w] != V[w+1] and \
            np.any([(EB[k] - (Q1 * np.sqrt(V[w+1] * np.log(H)) - l[V[w]-1, k]) / (V[w+1] - V[w])) < 0 for k in range(m)]):
            p = np.empty((m, ))
            p[:] = np.inf
        
        else:
            
            if V[w] != V[w+1]:
                bb = EB - (Q1 * np.sqrt(V[w+1] * np.log(H)) - l[V[w]-1, :]) / (V[w+1] - V[w])
            else:
                bb = EB + l[V[w]-1, :] / (H - V[w])
            
            if solver == "pulp":
                p = _solve_lp_by_pulp(samples, bb, V[w] - 1, timeLimitPulp=timeLimitPulp)
            elif solver == "gd":
                p = _solve_lp_by_gd(samples, bb, V[w] - 1, timeLimitGd=timeLimitGd, 
                               maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
            elif solver == "auto":
                p = _solve_lp_by_auto(samples, bb, V[w] - 1, 
                                      timeLimitPulp=timeLimitPulp, 
                                      timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
            else:
                raise ValueError(f"Unknown solver: {solver}")
            
        for t in range(V[w], V[w + 1]):
            
            xt = int(np.all(l[t-1, :] >= a[t-1, :]) and (r[t-1] > np.dot(a[t-1, :], p)))
            
            cnt_not_filled += int((r[t-1] > np.dot(a[t-1, :], p)) and (not np.all(l[t-1, :] >= a[t-1, :])))
      
            l[t, :] = l[t-1, :] - a[t-1, :] * xt + b[t-1, :]
            
            R += r[t-1] * xt
            
    
    return R, l, cnt_not_filled


def ourAlgorithm_part2(samples, C3=5, 
                       solver="pulp",
                       timeLimitPulp=15, 
                       timeLimitGd=3, maxEpochGd=1e6, epsGd=1e-6, lrGd=1e-3):

    r, a, b = samples
    T = len(r)
    m = a.shape[1]
    H = T//2
    
    # first solve p*
    bb = b[:H//2, :].sum(axis=0) / (H // 2)
    
    if solver == "pulp":
        p = _solve_lp_by_pulp(samples, bb, H // 2, timeLimitPulp=timeLimitPulp)
    elif solver == "gd":
        p = _solve_lp_by_gd(samples, bb, H // 2, timeLimitGd=timeLimitGd, 
                               maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    elif solver == "auto":
        p = _solve_lp_by_auto(samples, bb, H // 2, 
                              timeLimitPulp=timeLimitPulp, 
                              timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    else:
        raise ValueError(f"Unknown solver: {solver}")   
    
    # then calculate l^
    l = np.zeros(m)
    for j in range(m):
        l[j] = np.sum([b[k-1][j] - a[k-1][j] * int(r[k-1] > np.dot(a[k-1, :], p)) 
                       for k in range(H // 2 + 1, H + 1)])
    
    # then detect binding set IB^
    # we do not directly return IB^, 
    # but we will return an np.ndarray indicating if j \in IB
    IB = (l <= C3 * np.sqrt(H*np.log(H))).astype(int)
    
    # Estimate the mean per-period replenishment
    B = np.zeros(m)
    for j in range(m):
        B[j] = np.sum([b[k][j] for k in range(H)]) / H
        
    # we do not return an explicit f^ here
    # but we will remember them in mind and directly use it in part 3
    # f^(p', B) = f(p', B', samples_{t\in [H]})
    
    return IB, B


def ourAlgorithm(
    samples, EB, C3=5, C4=5, C5=1.3, Q1=1, 
    solver="pulp",
    timeLimitPulp=15, 
    timeLimitGd=3, maxEpochGd=1e6, epsGd=1e-6, lrGd=1e-3):
    
    r, a, b = samples
    T = len(r)
    m = a.shape[1]
    H = T//2
    
    R1, l1, cnt_stage1 = ourAlgorithm_part1(samples, EB, C5, Q1, solver=solver,
                                            timeLimitPulp=timeLimitPulp, 
                                            timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    IB, B = ourAlgorithm_part2(samples, C3, solver=solver,
                               timeLimitPulp=timeLimitPulp, 
                               timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    
    # print(l1[:, -1])
    # print("R stage1:", R1)
    
    # additionally solve R^pi1
    if solver == "pulp":
        p = _solve_lp_by_pulp(samples, EB, H, timeLimitPulp=timeLimitPulp)
    elif solver == "gd":
        p = _solve_lp_by_gd(samples, EB, H, timeLimitGd=timeLimitGd, 
                             maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    elif solver == "auto":
        p = _solve_lp_by_auto(samples, EB, H, 
                              timeLimitPulp=timeLimitPulp, 
                              timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    else:
        raise ValueError(f"Unknown solver: {solver}")   

    R_pi = R1 + np.dot(p, l1[-1, :])
    
    
    NU = int(np.floor(np.log(H)/np.log(C5)))
    U = np.zeros(NU + 1, dtype=int)
    U[0] = 1 + H
    for s in range(1, NU + 1):
        U[s] = int(np.floor(T + 2 - C5 ** (NU + 1 - (s + 1))))
    # print(U)
        
    # TODO: adjust V automatically
    # U_inv = []
    # for w in range(NU//4*3):
    #     U_inv.append(C5 ** w)
    # while U_inv[-1] * 1.1 <= H:
    #     U_inv.append(U_inv[-1] * 1.1)
    # U_inv.append(H+1)
    # NU = len(U_inv) - 1
    # U = np.array(list(map(lambda x: int(np.floor(T + 2 - x)), U_inv[::-1])))
    # print(U)
    
    # another ways to avoid V[w] == V[w+1], backward here
    # TODO:
    for s in range(1, NU + 1)[::-1]:
        if U[s] <= U[s-1]:
            U[s-1] = U[s] - 1
    while U[0] < H + 1:
        U = U[1:]
    NU = len(U) - 1
    # print(U)
        
    l = np.zeros((U[NU], m))
    l[:U[0], :] = l1
    R = R1
    
    cnt_stage2 = 0
    
    for s in range(NU):
        
        if U[s+1] != U[s] and \
                np.any([(B + IB / (U[s+1] - U[s]) * (l[U[s]-1, :] - C4 * np.sqrt(C5 ** (NU + 1 - (s + 1)) * np.log(H))))[k] < 0 for k in range(m)]):
            p = np.empty((m, ))
            p[:] = np.inf
            
        else:

            if U[s+1] == U[s]:
                tilde_B = B + (l[U[s]-1, :] / (T - U[s] + 1))
 
            else:  
                tilde_B = B + IB / (U[s+1] - U[s]) * \
                    (l[U[s]-1, :] - C4 * np.sqrt(C5 ** (NU + 1 - (s + 1)) * np.log(H)))
            
            if solver == "pulp":
                p = _solve_lp_by_pulp(samples, tilde_B, H, timeLimitPulp=timeLimitPulp)
            elif solver == "gd":
                p = _solve_lp_by_gd(samples, tilde_B, H, timeLimitGd=timeLimitGd, 
                                     maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
            elif solver == "auto":
                p = _solve_lp_by_auto(samples, tilde_B, H, 
                                      timeLimitPulp=timeLimitPulp, 
                                      timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
            else:
                raise ValueError(f"Unknown solver: {solver}")
                
        for t in range(U[s], U[s+1]):
            
            xt = int(np.all(l[t-1, :] >= a[t-1, :]) and (r[t-1] > np.dot(a[t-1, :], p)))
            
            cnt_stage2 += int((r[t-1] > np.dot(a[t-1, :], p)) and (not np.all(l[t-1, :] >= a[t-1, :])))

            l[t, :] = l[t-1, :] - a[t-1, :] * xt + b[t-1, :]
            
            R += r[t-1] * xt

    # print("R stage2:", R-R1)
    # print(l[:,-1])
    return R, cnt_stage1, cnt_stage2, R_pi, l
    


if __name__ == "__main__":
    
    from utils import distribution_generator_20
    np.random.seed(0)
    
    C3 = 5
    C4 = 0.2
    C5 = 1.3
    Q1 = 0.2
    
    timeLimitPulp = 100000
    solver="auto"
    
    timeLimitGd = 10
    maxEpochGd = 50000
    epsGd = 1e-6
    lrGd = 1
    
    T = 5000
    m = 5
    
    r, a, b, EB = distribution_generator_20(T=T, m=m, gamma=0)
    samples = (r, a, b)
    
    t = time.time()
    reward_bench = benchmark_relaxed(samples, timeLimitPulp)
    # reward_bench = benchmark(samples, timeLimitPulp)
    print(f"time_bench: {time.time() - t}")
    
    # t = time.time()
    # reward_prev, cnt_prev, l_prev = prev_algorithm(samples, solver=solver, 
    #                                                timeLimitPulp=timeLimitPulp,
    #                                                timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    # print(f"time_prev: {time.time() - t}")
    
    # t = time.time()
    # reward_part1_bench = benchmark_relaxed((r[:T//2], a[:T//2], b[:T//2]), timeLimitPulp)
    # print(f"time_part1_bench: {time.time() - t}")
    
    # t = time.time()
    # reward_our, cnt1, cnt2, reward_pi1, l = ourAlgorithm(samples, EB, C3, C4, C5, Q1, solver=solver, 
    #                                                      timeLimitPulp=timeLimitPulp,
    #                                                      timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    print(f"time_our: {time.time() - t}")
    print()
    
    print(f"reward_bench: {reward_bench}")
    # print(f"reward_prev: {reward_prev}")
    # print(f"reward_our: {reward_our}")
    # print()
    
    # print(f"reward_part1_bench: {reward_part1_bench}")
    # print(f"reward_pi1: {reward_pi1}")
    # print()
    
    # print(f"cnt1: {cnt1}")
    # print(f"cnt2: {cnt2}")
    # print(f"cnt_prev: {cnt_prev}")
    # print()
    
    # timeLimit = 100
    # solver="pulp"
    
    # # reward_bench = benchmark_relaxed(samples, timeLimit=timeLimit)
    # reward_prev, cnt_prev, l_prev = prev_algorithm(samples, timeLimit=timeLimit, solver=solver)
    # # reward_part1_bench = benchmark_relaxed((r[:T//2], a[:T//2], b[:T//2]), timeLimit=timeLimit)
    
    # reward_our, cnt1, cnt2, reward_pi1, l = ourAlgorithm(samples, EB, C3, C4, C5, Q1, timeLimit, solver=solver)
    
    # # print(f"reward_bench: {reward_bench}")
    # print(f"reward_prev: {reward_prev}")
    # print(f"reward_our: {reward_our}")
    # print()
    
    # # print(f"reward_part1_bench: {reward_part1_bench}")
    # print(f"reward_pi1: {reward_pi1}")
    # print()
    
    # print(f"cnt1: {cnt1}")
    # print(f"cnt2: {cnt2}")
    # print(f"cnt_prev: {cnt_prev}")
    # print()