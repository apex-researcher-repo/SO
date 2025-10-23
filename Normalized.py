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



# normalizing function:

def normalize(df,method = None):
  
    if (method == None):
        return "Method not defined"
    else: 
        if (method == 'minmax'):
             ndf=(df-df.min())/(df.max()-df.min())

        elif (method == 'mean'):
             ndf=(df-df.mean())/df.std()

        return ndf