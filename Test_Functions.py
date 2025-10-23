import os
import csv
import math
import numpy as np
import pandas as pd
import seaborn as sns
import scipy.stats as st
import numpy.matlib as mat





def rosenbrock(x,d):
    y = (100*pow(x[1:d].reset_index(drop=True).subtract(pow(x[0:d-1],2),fill_value=0),2)+pow((1-x[0:d-1]),2))
    sum = y[0].sum()   
    return sum


def rastrigin(x,d):
    s=pow(x[0:d],2)-10*np.cos(2*math.pi*x[0:d])
    y0 = s.sum()
    y=(10*d)+y0
    return y


def branin(x,d):
    y = a * pow(x[1:] - (b * (x[:1]**2)) + (c * x[:1]) - r,2) + (s * (1 - t) * np.cos(x[:1])) + s
    return y

a = 1
b = 5.1/4*(math.pi**2)
c = 5/(math.pi)
r = 6
s = 10
t = 1/(8*math.pi)


def camel(x,d):
    y = ((4 - (2.1 * x[:1]**2)+(pow(x[:1],4)/3))*(x[:1]**2))+(x[:1]*x[1:])+((-4 + (4*x[1:]**2))*(x[1:]**2))
    return y


def gold(x,d):
    y = (1 + pow(x[:1]+x[1:]+1,2) * (19 - (14*x[:1])+(3*x[:1]**2) - (14*x[1:]) + (6*x[:1]*x[1:]) + (3*x[1:]**2))) * (30 + pow(2*x[:1]-3*x[1:],2) * (18 - (32*x[:1])+(12*x[:1]**2) + (48*x[1:]) - (36*x[:1]*x[1:]) + (27*x[1:]**2)))
    return y


def shubert(x,d):
    for i in range(1,5):
        y = (i * np.cos((i+1)*x[:1]+i).sum())*(i * np.cos((i+1)*x[1:]+i).sum())
    return y 


def sphere(x,d):
    y = pow(x[:],2)
    sum = y.sum()
    return sum


def ackley(x,d):
    a=20
    b=0.2
    c=2*np.pi
    y= -a * np.exp(-b * np.sqrt(np.sum(pow(x[:],2)) / d)) - np.exp(np.sum(np.cos(c * (x[:]*(math.pi/180))) / d))+ a+ np.exp(1)
    return y



def ctf(x,d):
    a1=pow(x[:1],2)
    a2=pow(x[1:],2)
    a3=np.array(a1)+np.array(a2)
    a=np.abs(100-np.sqrt(a3/np.pi))
    b1=np.sin(np.array(x[:1])*(math.pi/180))*np.sin(np.array(x[1:])*(math.pi/180))
    b=np.abs((b1)*np.exp(a))+1
    c=-0.0001*np.array(pow(b,0.1))
    return c



def holder(x,d):
    a1=pow(x[:1],2)
    a2=pow(x[1:],2)
    a3=np.array(a1)+np.array(a2)
    a=np.abs(1-np.sqrt(a3/np.pi))
    b1=np.sin(np.array(x[:1])*(math.pi/180))*np.cos(np.array(x[1:])*(math.pi/180))
    b=np.abs((b1)*np.exp(a))
    return -b

