import playing.qc_integrals as qc_integrals
import numpy as np

alpha = 1.0
beta = 1.0

A = [0.0, 0.0, 0.0]
B = [0.0, 0.0, 0.0]

S_cpp = qc_integrals.overlap(alpha, beta, A, B)

S_exact = (np.pi / 2)**1.5

print("C++:", S_cpp)
print("Analytical:", S_exact)

assert np.isclose(S_cpp, S_exact)
