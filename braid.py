import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
from scipy.integrate import odeint
from scipy.integrate import solve_bvp
import math


sample_rate = 2**10
L = 1

x = np.linspace(0,L,L*sample_rate)


a = 1
b = 1
braid_width = 0.1
number_of_braids = 1000

omega = np.pi * number_of_braids / L



def dSdx(x, S, p):
    y1, y2 = S
    k = p[0]
    #rho = a + b*np.abs(np.sin(omega*x))
    
    #rho = 1
    
    rho1 = a + b*np.sin(omega*x)**2

    rho2 = 2*np.ones(len(x))

    rho = rho1*rho2/2

    index_1 = int(0.75*len(x))
    index_2 = int(0.95*len(x))

    for i in range(index_1, index_2):
        rho[i] = 3
    for i in range(index_2+1, len(x)):
        rho[i] = 4

    return np.vstack((y2,-k**2 * rho * y1))

def bc(y0,yL,p):
    k=p[0]
    return np.array([y0[0],yL[0],y0[1]-k])

harmonics = []

fig = plt.figure(figsize=(9,6))

kmax = 19
multiplier = 2

for j in range(1,kmax):
    #k0 = j*np.pi/L

    k0 = multiplier*j

    y_guess =  np.sin(k0 * x)
    v_guess =  k0 * np.cos(k0 * x)

    initial_guess = np.array([y_guess,v_guess])

    sol = solve_bvp(dSdx, bc=bc, x=x, y=initial_guess, p=[k0], verbose=0)

    harmonics.append(round(sol.p[0],4))
    
    x_plot = np.linspace(0,L,2**20)

    plt.subplot(3, 6, j)
    plt.plot(x_plot, sol.sol(x_plot)[0])
    plt.title(f'k0={round(k0,2)}, k={round(sol.p[0],2)}')

    
plt.tight_layout()
plt.show()



print(np.array(harmonics)/harmonics[0])