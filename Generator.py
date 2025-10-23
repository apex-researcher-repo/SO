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
from Test_Functions import rosenbrock, rastrigin, branin, camel, gold, shubert, sphere, ackley, ctf, holder
from Normalized import normalize



def generator(func,num_obs,high,low,dim):
    #np.random.seed(42)

    if(func == 'rosenbrock'):
        basket1       = {'values':[],'total': []} 
        for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
            np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
            total     = rosenbrock(pd.DataFrame(np_array1),dim)
#             total     = rosenbrock(normalize(pd.DataFrame(np_array1),'minmax'),dim)
            basket1['values'].append(np_array1)
            basket1['total'].append(total)

        df    = pd.DataFrame(basket1)
        dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
        dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

        # Unlabeled data:

        basket2   = {'values':[],'total': []}
        for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
            np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
            total     = rosenbrock(pd.DataFrame(np_array2),dim)
#             total     = rosenbrock(normalize(pd.DataFrame(np_array2),'minmax'),dim)
            basket2['values'].append(np_array2)
            basket2['total'].append(total)
        dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
        dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
        
    elif(func == 'rastrigin'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = rastrigin(pd.DataFrame(np_array1*(math.pi/180)),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)

            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = rastrigin(pd.DataFrame((np_array2*(math.pi/180))),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
    elif(func == 'branin'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = branin((np_array1*(math.pi/180)),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)
            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = branin((np_array2*(math.pi/180)),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
    elif(func == 'camel'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = camel((np_array1*(math.pi/180)),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)
            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = camel((np_array2*(math.pi/180)),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
    elif(func == 'gold'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = gold((np_array1*(math.pi/180)),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)
            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = gold((np_array2*(math.pi/180)),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
    elif(func == 'shubert'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = shubert((np_array1*(math.pi/180)),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)
            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = shubert((np_array2*(math.pi/180)),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
    elif(func == 'sphere'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = sphere(pd.DataFrame(np_array1),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)

            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = sphere(pd.DataFrame(np_array2),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
    elif(func == 'ackley'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = ackley(pd.DataFrame(np_array1),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)

            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = ackley(pd.DataFrame(np_array2),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
    elif(func == 'ctf'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = ctf(pd.DataFrame(np_array1),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)

            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = ctf(pd.DataFrame(np_array2),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
    elif(func == 'holder'):
            basket1       = {'values':[],'total': []}
            for i in range(0,num_obs*2 // 3): # the number of iteration for gerenating samples
                np_array1 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = holder(pd.DataFrame(np_array1),dim)
                basket1['values'].append(np_array1)
                basket1['total'].append(total)

            df    = pd.DataFrame(basket1)
            dfx   = pd.DataFrame(np.array(basket1['values']).reshape(-1,dim)).add_prefix('x_')
            dfy   = pd.DataFrame(np.array(basket1['total']).reshape(-1,1)).add_prefix('y_')

            # Unlabeled data:

            basket2   = {'values':[],'total': []}
            for i in range(num_obs*2 // 3,num_obs): # the number of iteration for gerenating samples
                np_array2 = np.array(np.random.uniform(low=low, high=high, size=(dim,)))
                total     = holder(pd.DataFrame(np_array2),dim)
                basket2['values'].append(np_array2)
                basket2['total'].append(total)
            dfx_ulb   = pd.DataFrame(np.array(basket2['values']).reshape(-1,dim)).add_prefix('x_')
            dfy_ulb   = pd.DataFrame(np.array(basket2['total']).reshape(-1,1)).add_prefix('y_')
            
     
            
    return df,dfx,dfy,dfx_ulb,dfy_ulb