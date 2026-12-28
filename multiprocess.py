import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import multiprocessing as mp
# mp.set_start_method("spawn", force=True)

import numpy as np
import json
import time
import psutil
from tqdm import tqdm
import matplotlib.pyplot as plt
import argparse

from algorithm import benchmark_relaxed, prev_algorithm, ourAlgorithm
from utils import distribution_generator_20, distribution_generator_21, distribution_generator_22

def work_fixed(args):

    dist_idx, m, seed, T, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver = args
    
    np.random.seed(seed)
    
    dist = [
        distribution_generator_20,
        distribution_generator_21,
        distribution_generator_22
    ][dist_idx]
    
    r, a, b, EB = dist(T, m=m, gamma=gamma)
    samples = (r, a, b)
        
    reward_bench = benchmark_relaxed(samples, timeLimit=timeLimitPulp)
    reward_prev, cnt_prev, l_prev = prev_algorithm(samples, solver=solver, 
                                                   timeLimitPulp=timeLimitPulp,
                                                   timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)
    reward_part1_bench = benchmark_relaxed((r[:T//2], a[:T//2, :], b[:T//2, :]), timeLimit=timeLimitPulp)

    # print(f"finish work_fixed dist_idx={dist_idx}, m={m}, seed={seed}, T={T}, timeLimit={timeLimit}")
    
    if seed not in [2020, 2021] or T not in [10000, 50000, 100000]:
        l_prev = None

    return (dist_idx, m, seed, T, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver), \
        (reward_bench, reward_prev, None, None, None, reward_part1_bench, None, None, cnt_prev, l_prev)

def work_flexibled(args):
    
    dist_idx, m, seed, T, C3, C4, C5, Q1, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver = args
    
    np.random.seed(seed)
    
    dist = [
        distribution_generator_20,
        distribution_generator_21,
        distribution_generator_22
    ][dist_idx]
    
    r, a, b, EB = dist(T, m=m, gamma=gamma)
    samples = (r, a, b)
    
    reward_our, cnt1, cnt2, reward_pi1, l = ourAlgorithm(samples, EB, C3, C4, C5, Q1, solver=solver, 
                                                         timeLimitPulp=timeLimitPulp,
                                                         timeLimitGd=timeLimitGd, maxEpochGd=maxEpochGd, epsGd=epsGd, lrGd=lrGd)

    # print(f"finish work_flexibled dist_idx={dist_idx}, m={m}, seed={seed}, T={T}, C3={C3}, C4={C4}, C5={C5}, Q1={Q1}, timeLimit={timeLimit}")
    
    if seed not in [2020, 2021] or T not in [10000, 50000, 100000]:
        l = None
    return (dist_idx, m, seed, T, C3, C4, C5, Q1, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver), \
        (None, None, reward_our, cnt1, cnt2, None, reward_pi1, l, None, None)

def dispatch(task):
    tag, args = task
    if tag == "flex":
        return work_flexibled(args)
    elif tag == "fixed":
        return work_fixed(args)



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_idx", type=int, default=40)
    parser.add_argument("--num_threads", type=int, default=72)
    
    parser.add_argument("--solver", type=str, default="auto")
    parser.add_argument("--timeLimitPulp", type=int, default=1000)
    parser.add_argument("--timeLimitGd", type=int, default=10)
    parser.add_argument("--maxEpochGd", type=int, default=50000)
    parser.add_argument("--epsGd", type=float, default=1e-5)
    parser.add_argument("--lrGd", type=float, default=1)
    
    parser.add_argument("--dist_idx", type=int, choices=[0, 1, 2], default=1, 
                        help="distribution index (0 is indep with fixed b, 1 indep with b in uniform, 2 is r=sum(a))")
    parser.add_argument("--ms", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--C3s", type=float, nargs="+", default=[5])
    parser.add_argument("--C4s", type=float, nargs="+", default=[0.3])
    parser.add_argument("--C5s", type=float, nargs="+", default=[1.7])
    parser.add_argument("--Q1s", type=float, nargs="+", default=[0.3])
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.5, 1.0])
    parser.add_argument("--Ts", type=int, nargs="+", default=[10000, 50000, 100000])
    parser.add_argument("--num_seeds", type=int, default=100)

    args = parser.parse_args()
    
    solver = args.solver
    timeLimitPulp = args.timeLimitPulp
    timeLimitGd = args.timeLimitGd 
    maxEpochGd = args.maxEpochGd
    epsGd = args.epsGd
    lrGd = args.lrGd
     
    dist_idx = args.dist_idx
    
    seed_generator = range(2000, 2000 + args.num_seeds)

    
    tasks = [
        ("flex", (dist_idx, m, seed, T, C3, C4, C5, Q1, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver))
        for m in args.ms
        for seed in seed_generator
        for T in args.Ts
        for C3 in args.C3s
        for C4 in args.C4s
        for C5 in args.C5s
        for Q1 in args.Q1s
        for gamma in args.gammas
    ]

    tasks_fixed = list(set([
        ("fixed", (dist_idx, m, seed, T, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver))
        for (_, (dist_idx, m, seed, T, C3, C4, C5, Q1, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver)) in tasks
    ]))
    
    print(f"total tasks: {len(tasks)}")
    print(f"total tasks_fixed: {len(tasks_fixed)}")

    total_tasks = tasks + tasks_fixed

    with mp.Pool(processes=args.num_threads) as pool:
        results = list(tqdm(
            pool.imap_unordered(dispatch, total_tasks, chunksize=1),
            total=len(total_tasks)
        ))
              
    results_fixed = {}
    results_flex = {}
    for r in results:
        if r[1][0] is None:
            results_flex[r[0]] = r[1]
        else:
            results_fixed[r[0]] = r[1]
        
    if not os.path.exists(f"./exp_results/exp{args.exp_idx}"):
        os.mkdir(f"./exp_results/exp{args.exp_idx}")
        os.mkdir(f"./exp_results/exp{args.exp_idx}/plots_inventory")
        os.mkdir(f"./exp_results/exp{args.exp_idx}/plots_regrets")
        os.mkdir(f"./exp_results/exp{args.exp_idx}/plots_cnt")
        os.mkdir(f"./exp_results/exp{args.exp_idx}/results")
        
    records = []
    maximum_inventory_plots = 5000
    cnt_inventory_plots = 0
    for ((dist_idx, m, seed, T, C3, C4, C5, Q1, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver), \
        (_, _, reward_our, cnt1, cnt2, _, reward_pi1, l, _, _)) \
        in results_flex.items():
            
        reward_bench, reward_prev, _, _, _, reward_part1_bench, _, _, cnt_prev, l_prev = \
            results_fixed[(dist_idx, m, seed, T, gamma, timeLimitPulp, timeLimitGd, maxEpochGd, epsGd, lrGd, solver)]
            
        records.append({
            "dist_idx": dist_idx,
            "m": m,
            "gamma": gamma,
            "seed": seed,
            "T": T,
            "C3": C3,
            "C4": C4,
            "C5": C5,
            "Q1": Q1,
            "reward_bench": reward_bench,
            "reward_prev": reward_prev,
            "reward_our": reward_our,
            "reward_part1_bench": reward_part1_bench,
            "reward_pi1": reward_pi1,
            "cnt1": cnt1,
            "cnt2": cnt2,
            # "l": l,
            "cnt_prev": cnt_prev,
            # "l_prev": l_prev,
        })
        
        if seed in [2020, 2021] and \
            cnt_inventory_plots < maximum_inventory_plots and \
            T in [10000, 50000, 100000]:
            for m_index in range(m):
                plt.clf()
                plt.cla()
                plt.plot(l_prev[:, m_index], label="Baseline (Li & Ye 2022)")
                plt.plot(l[:, m_index], label="Our Method")
                plt.xlabel("T")
                plt.ylabel("Inventory Level")
                plt.legend()
                plt.title(f"m={m}, C3={C3}, C4={C4}, C5={C5}, Q1={Q1}, gamma={gamma}, seed={seed}, m_index={m_index}")
                plt.savefig(f"./exp_results/exp{args.exp_idx}/plots_inventory/inventory_{m}_{seed}_{T}_{C3}_{C4}_{C5}_{Q1}_{gamma}_{m_index}.png")
                cnt_inventory_plots += 1

    with open(f"./exp_results/exp{args.exp_idx}/results/results_test.json", "w") as f:
        json.dump(records, f, indent=4)
        
        
    for m in args.ms:
        for C4 in args.C4s:
            for C5 in args.C5s:
                for Q1 in args.Q1s:
                    for gamma in args.gammas:
                        selected_records = [
                            record
                            for record in records
                            if record["dist_idx"] == dist_idx
                            and record["m"] == m
                            and record["C3"] == C3
                            and record["C4"] == C4
                            and record["C5"] == C5
                            and record["Q1"] == Q1
                            and record["gamma"] == gamma
                        ]

                        Ts = sorted(set(record["T"] for record in selected_records))
                        prev_regrets = []
                        our_regrets = []

                        for T in Ts:
                            records_T = [record for record in selected_records if record["T"] == T]
                            
                            prev_regrets.append(
                                sum(record["reward_bench"] - record["reward_prev"] for record in records_T) / len(records_T)
                            )
                            our_regrets.append(
                                sum(record["reward_bench"] - record["reward_our"] for record in records_T) / len(records_T)
                            )
                        plt.clf()
                        plt.cla()
                        plt.plot(Ts, prev_regrets, "o-", label="Baseline (Li & Ye 2022)")
                        plt.plot(Ts, our_regrets, "o-", label="Our Method")
                        plt.xlabel("T")
                        plt.ylabel("Regret")
                        # plt.xscale("log")
                        # plt.yscale("log")
                        plt.legend()
                        # plt.title(f"dist_idx={dist_idx}, m={m}, C3={C3}, C4={C4}, C5={C5}, Q1={Q1}")
                        plt.savefig(f"./exp_results/exp{args.exp_idx}/plots_regrets/m={m}_C3={C3}_C4={C4}_C5={C5}_Q1={Q1}_gamma={gamma}.png")
                        
                        
                        
                        cnt1 = []
                        cnt_prev = []

                        for T in Ts:
                            records_T = [record for record in selected_records if record["T"] == T]
                            
                            cnt1.append(
                                sum(record["cnt1"] for record in records_T) / len(records_T) + sum(record["cnt2"] for record in records_T) / len(records_T)
                            )
                            cnt_prev.append(
                                sum(record["cnt_prev"] for record in records_T) / len(records_T)
                            )
                        
                        plt.clf()
                        plt.cla()
                        plt.plot(Ts, cnt_prev, "o-", label="Baseline (Li & Ye 2022)")
                        plt.plot(Ts, cnt1, "o-", label="Our Method")
                        plt.xlabel("T")
                        plt.ylabel("# of stockout events")
                        plt.legend()
                        # plt.title(f"dist_idx={dist_idx}, m={m}, C3={C3}, C4={C4}, C5={C5}, Q1={Q1}")
                        plt.savefig(f"./exp_results/exp{args.exp_idx}/plots_cnt/m={m}_C3={C3}_C4={C4}_C5={C5}_Q1={Q1}_gamma={gamma}.png")
                        plt.show()
