import matplotlib.pyplot as plt
import json
import gzip
import numpy as np

exp_idx = 43
dist_idx = 1

ms = [5, 10]
C3 = 5
C4s = [0.3]
C5s = [1.7]
Q1s = [0.3]
gammas = [0]

seeds = [2020, 2021]
Ts = [50000]

with gzip.open(f"./exp_results/exp{exp_idx}/results/results_test1.json.gz", "rt", encoding="utf-8") as f:
    records = json.load(f)

for T in Ts:
    for seed in seeds:
        for m in ms:
            for C4 in C4s:
                for C5 in C5s:
                    for Q1 in Q1s:
                        for gamma in gammas:
                            selected_records = [
                                record
                                for record in records
                                if record["dist_idx"] == dist_idx
                                and record["seed"] == seed
                                and record["T"] == T
                                and record["m"] == m
                                and record["C3"] == C3
                                and record["C4"] == C4
                                and record["C5"] == C5
                                and record["Q1"] == Q1
                                and record["gamma"] == gamma
                            ]
                            
                            assert len(selected_records) == 1
                            
                            l_prev = np.array(selected_records[0]["l_prev"])
                            l = np.array(selected_records[0]["l"])
                            
                            for m_index in range(m):
                                
                                plt.clf()
                                plt.cla()
                                plt.plot(l_prev[:, m_index], label="Baseline (Li & Ye 2022)")
                                plt.plot(l[:, m_index], label="Our Method")
                                plt.xlabel("T")
                                plt.ylabel("Inventory Level")
                                plt.legend()
                                plt.title(f"m={m}, C3={C3}, C4={C4}, C5={C5}, Q1={Q1}, gamma={gamma}, seed={seed}, m_index={m_index}")
                                plt.savefig(f"./exp_results/exp{exp_idx}/plots_inventory/inventory_{m}_{seed}_{T}_{C3}_{C4}_{C5}_{Q1}_{gamma}_{m_index}.png")





exp_idx = 43
dist_idx = 2

ms = [5, 10]
C3 = 5
C4s = [0.3]
C5s = [1.7]
Q1s = [0.3]
gammas = [0.5, 1.0, 5.0]

seeds = [2020, 2021]
Ts = [50000]

with gzip.open(f"./exp_results/exp{exp_idx}/results/results_test2.json.gz", "rt", encoding="utf-8") as f:
    records = json.load(f)

for T in Ts:
    for seed in seeds:
        for m in ms:
            for C4 in C4s:
                for C5 in C5s:
                    for Q1 in Q1s:
                        for gamma in gammas:
                            selected_records = [
                                record
                                for record in records
                                if record["dist_idx"] == dist_idx
                                and record["seed"] == seed
                                and record["T"] == T
                                and record["m"] == m
                                and record["C3"] == C3
                                and record["C4"] == C4
                                and record["C5"] == C5
                                and record["Q1"] == Q1
                                and record["gamma"] == gamma
                            ]
                            
                            assert len(selected_records) == 1
                            
                            l_prev = np.array(selected_records[0]["l_prev"])
                            l = np.array(selected_records[0]["l"])
                            
                            for m_index in range(m):
                                
                                plt.clf()
                                plt.cla()
                                plt.plot(l_prev[:, m_index], label="Baseline (Li & Ye 2022)")
                                plt.plot(l[:, m_index], label="Our Method")
                                plt.xlabel("T")
                                plt.ylabel("Inventory Level")
                                plt.legend()
                                plt.title(f"m={m}, C3={C3}, C4={C4}, C5={C5}, Q1={Q1}, gamma={gamma}, seed={seed}, m_index={m_index}")
                                plt.savefig(f"./exp_results/exp{exp_idx}/plots_inventory/inventory_{m}_{seed}_{T}_{C3}_{C4}_{C5}_{Q1}_{gamma}_{m_index}.png")
