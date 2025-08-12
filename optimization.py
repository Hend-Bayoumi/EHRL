# -*- coding: utf-8 -*-


import numpy as np
from scipy.special import lambertw





def newtons_raphson(g, M, weights=[]):
    # Newton's Raphson algorithm
    # average time to find the optimal: [time estimate]

    # parameters and equations
    c = 100
    p = 3 #trasmitted power
    u = 0.7 #	Energy harvesting efficiency
    phai = ((u * p) ** (1.0 / 3)) / c #local computing coffecient
    ki = 10 ** -26 # CPU energy coffecient
    eta2 = u * p / 10 ** -10 # term myu p / N0
    B = 2 * 10 ** 6  #channel Bandwidth
    Vu = 1.1
    epsilon = B / (Vu * np.log(2)) #	Constant spectral efficiency factor
    x = []  # a = x[0], and tau_j = a[1:]

    M0 = np.where(M == 0)[0]
    M1 = np.where(M == 1)[0]

    gi = np.array([g[i] for i in M0])
    gj = np.array([g[i] for i in M1])

    if len(weights) == 0:
        # default weights [1, 1.5, 1, 1.5, 1, 1.5, ...]
        weights = [1.5 if i % 2 == 1 else 1 for i in range(len(M))]

    wi = np.array([weights[M0[i]] for i in range(len(M0))])
    wj = np.array([weights[M1[i]] for i in range(len(M1))])

    def sum_rate(x):
        
        sum1 = sum(wi * phai * (gi / ki) * (1.0 / 3) * x[0] * (1.0 / 3))
        sum2 = 0
        for i in range(len(M1)):
            sum2 += wj[i] * epsilon * x[i + 1] * np.log(1 + eta2 * gj[i] * 2 * x[0] / x[i + 1])
        return sum1 + sum2

    def phi(v, j):
        return 1 / (-1 - 1 / (lambertw(-1 / (np.exp(1 + v / wj[j] / epsilon))).real))

    def p1(v):
        p1 = 0
        for j in range(len(M1)):
            p1 += gj[j] ** 2 * phi(v, j)

        return 1 / (1 + p1 * eta2)

    def Q(v):
       # sum1 = sum(wi * eta1 * (hi / ki) * (1.0 / 3) * x[0] * (1.0 / 3))
        sum1 = sum(wi * phai * (gi / ki) * (1.0 / 3)) * p1(v) * (-2 / 3) / 3
        sum2 = 0
        for j in range(len(M1)):
            sum2 += wj[j] * gj[j] * 2 / (1 + 1 / phi(v, j))
          #  sum2 += wj[i] * epsilon * x[i + 1] * ((2*eta2*hj[i]*x[0]) /(x[i+1] *(eta2* hj[i]**2*x[0]+x[i+1])))
        return sum1 + sum2 * epsilon * eta2 - v

    def dQdv(v):
     #   sum1 = sum((wi/3) * eta1 * (1 / ki) * (1.0 / 3) * x[0] * (1.0 / 3)*hi*(-2/3))
        sum1 =  sum(wi * phai * (gi / ki) * (1.0 / 3)) * (-2 / 3) / 3 * eta2 * p1(v)
        sum2 = 0
        for j in range(len(M1)):
            sum2 += wj[j] * gj[j] * 2 / (1 + 1 / phi(v, j)) * 2
        return sum1 + sum2 * epsilon * eta2
       
 


    # Newton's Raphson starts here
    v0 = 0.005 # Initial guess
    tol = 1e-5# tolerable error
    max_iter = 1000 # maximum steps

    for _ in range(max_iter):
        v = v0 - Q(v0) / dQdv(v0)
        if abs(v - v0) < tol:
            break
        v0 = v

    x.append(p1(v))
  #  print(p1(v))
    for j in range(len(M1)):
        x.append(gj[j] ** 2 * p1(v) * phi(v, j))
        

    return sum_rate(x), x[0], x[1:]










