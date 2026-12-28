import matplotlib.pyplot as plt
import json

exp_idx = 42
dist_idx = 2

ms = [5, 10]
C3 = 5
C4s = [0.3]
C5s = [1.7]
Q1s = [0.3]
gammas = [0.5, 1.0]

with open(f"./exp_results/exp{exp_idx}/results/results_test.json", "r") as f:
    records = json.load(f)

for m in ms:
    for C4 in C4s:
        for C5 in C5s:
            for Q1 in Q1s:
                for gamma in gammas:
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
                    plt.savefig(f"./exp_results/exp{exp_idx}/plots_regrets/m={m}_C3={C3}_C4={C4}_C5={C5}_Q1={Q1}_gamma={gamma}.png")
                    
                    
                    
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
                    plt.savefig(f"./exp_results/exp{exp_idx}/plots_cnt/m={m}_C3={C3}_C4={C4}_C5={C5}_Q1={Q1}_gamma={gamma}.png")