# exp40:

exp_idx = 40
num_threads = 72

C3 = 5

solver = "auto"
timeLimitPulp = 1000
timeLimitGd = 10 
maxEpochGd = 50000
epsGd = 1e-5
lrGd = 1
    
dist_idx = 1

seed_generator = range(2000, 2100)
ms = [5, 10]
C4s = [0.3]
C5s = [1.7]
Q1s = [0.3]
gammas = [0]
Ts = [50, 75, 100, 200, 300, 400, 500, 750, 1000, 
        2000, 3000, 4000, 5000, 7500, 
        10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000,
        60000, 65000, 70000, 75000, 80000, 85000, 90000, 95000, 100000]


# exp42:

exp_idx = 42
num_threads = 72

C3 = 5

solver = "auto"
timeLimitPulp = 1000
timeLimitGd = 10 
maxEpochGd = 50000
epsGd = 1e-5
lrGd = 1

dist_idx = 1

seed_generator = range(2000, 2100)
ms = [5, 10]
C4s = [0.3]
C5s = [1.7]
Q1s = [0.3]
gammas = [0.5, 1.0]
Ts = [50, 75, 100, 200, 300, 400, 500, 750, 1000, 
        2000, 3000, 4000, 5000, 7500, 
        10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000,
        60000, 65000, 70000, 75000, 80000, 85000, 90000, 95000, 100000]