from gurobipy import GRB
import gurobipy as gp

# Creating the indices of our points:

def pointidx(n):
    points = []
    for i in range(n):
        points.append('point'+str(i+1))
    return points

# Creating the indices of the kpoints:

def kpointidx(n):
    kpoints = []
    for i in range(n):
        kpoints.append('kpoint'+str(i+1))
    return kpoints

#Creating the phi structure:

def phigrb(points,phi):
    d1=zip(points,phi)
    return (dict(d1))

#Creating the truey structure:

def trueygrb(points,trueys):
    d1=zip(points,trueys)
    return (dict(d1))

# Creating the fhats structure:

def fhatpsgrb(points,fhatps):
    d1=zip(points,fhatps)
    return (dict(d1))

