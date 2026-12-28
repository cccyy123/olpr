import numpy as np

def distribution_generator_20(T, m=1, gamma=1):

    a = np.random.uniform(0, 1, size=(T, m))
    r = np.random.uniform(0, 10, size=(T,))
    b = np.ones((T, m)) * 0.25
    
    EB = np.ones(m) * 0.25

    return r, a, b, EB


def distribution_generator_21(T, m=1, gamma=1):

    a = np.random.uniform(0, 1, size=(T, m))
    r = np.random.uniform(0, 10, size=(T,))
    b = np.random.uniform(0, 0.5, size=(T, m))
    
    EB = np.ones(m) * 0.25

    return r, a, b, EB

def distribution_generator_22(T, m=1, gamma=1):

    a = np.random.normal(0.5, 1, size=(T, m))
    r = np.sum(a, axis=1) + np.random.normal(0, gamma, size=(T,))
    b = np.random.uniform(0, 0.5, size=(T, m))
    
    EB = np.ones(m) * 0.25

    return r, a, b, EB
