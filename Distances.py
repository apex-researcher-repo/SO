import warnings
warnings.filterwarnings('ignore')
import os
import csv
import math
import numpy as np
import pandas as pd
import seaborn as sns
import scipy.stats as st
import numpy.matlib as mat
from scipy.spatial.distance import cdist
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform






# Calculate the Euclidean distance between two points
epsilon = 0.5
c       = 1

def distance(X,Y):     
    D = cdist(X,Y, 'euclidean')
    return D
 
# Function to calculate K closest points of a target point (Xp = all the points, Xt = target point)
# Our target points are going to be testing data points xi
# Our k-closest points are going to be from training set xi_k


# This function gives the distances:
def k_dist(Xp, Xt, k, kernel = None):

    key_list   = np.array(Xp)
    value_list = distance(Xt, Xp)
#     print(value_list)
    
    distance_list = []
    

    for idx, test_point in enumerate(Xt): 
      
        distances = value_list[idx]
       

        min_value_index = sorted(range(len(distances)), key = lambda sub: distances[sub])[:k]
        distances       = np.array(distances)
        min_dist_points = key_list[min_value_index]
      # Phi of x_test and closest point
        r   = distances[min_value_index] 
        if (kernel == None):
            return "Method not defined"
        else:
            if (kernel == 'sublinear'):
                
                Phi = np.asmatrix(np.log(c*r + 1))
#                 Phi = np.asmatrix((np.log(r + 5))-4)

            elif (kernel == 'linear'):
                
                Phi = np.asmatrix(r)
            
            elif (kernel == 'superlinear'):
            
                Phi = np.asmatrix((np.exp(r)-1)/c)
#                 Phi = np.asmatrix((np.exp((r+13)/5)-10))
            
        distance_list.append( {"test point" : np.array(test_point).flatten(),"k-closest points" : min_dist_points,"distances": np.array(Phi)})
    return distance_list  