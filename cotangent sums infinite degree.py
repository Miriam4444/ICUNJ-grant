import numpy as np
import matplotlib.pyplot as plt

# number of terms being summed
N = int(10E4)

# sequence of L's initialized to 0
L = np.zeros(N)

# populate the L array with a sequence converging to 1
for i in range(N):
    L[i] = 1 - (-1)**i * 1/(i+2)**1.2

# initialize S (cot sum) and n (harmonic number)
S = 0
n = 10
k = n * np.pi/2
cotsum = []

# sum the cotangents
for i in range(N):
    S = S + np.cos(k*L[i])/np.sin(k*L[i])
    cotsum.append(S)

print(S)

# create array for the integer upper bounds in the partial sums
x = np.arange(0,N,1)

plt.plot(x, cotsum)
#plt.plot(x, np.log(x))
plt.title('partial cotangent sums and logarithm')
plt.show()