import warnings
warnings.filterwarnings('ignore')
import os
import csv
import math
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Normalized import normalize





def kernel_test(func,l1,h1,n1,l2,h2,n2,l3,h3,n3,l4,h4,n4,l5,h5,n5):
    
    if(func == 'lin_test'):
                  
            x1  = np.linspace(l1, h1, n1)
            x2  = np.linspace(l2, h2, n2)
            x3  = np.linspace(l3, h3, n3)
            x4  = np.linspace(l4, h4, n4)
            
            x12 = np.concatenate((x1,x2),axis=None)
            x34 = np.concatenate((x3,x4),axis=None)
            x1234 = np.concatenate((x12,x34),axis=None)

            y1 = np.array([np.minimum(np.abs(i-4), np.abs(i+4)) for i in x1234])

            # Testing Partition: 
            
            xts1 = np.linspace(l5, h5, n5)

            y2 = np.array([np.minimum(np.abs(i-4), np.abs(i+4)) for i in xts1])
       
            # Combining all the x and y together:
            
            yc  = np.concatenate((y1,y2),axis=None)
            xc  = np.concatenate((x1234,xts1),axis=None)

            df       = pd.DataFrame({'value':xc, 'total':yc})
            dfx      = pd.DataFrame(np.array(x1234).reshape(-1,1)).add_prefix('x_')
            dfy      = pd.DataFrame(y1.reshape(-1,1)).add_prefix('y_')
            dfx_ulb  = pd.DataFrame(np.array(xts1).reshape(-1,1)).add_prefix('x_')
            dfy_ulb  = pd.DataFrame(y2.reshape(-1,1)).add_prefix('y_')
            
            
            # plotting:
            
            yp1 = [np.minimum(np.abs(i-4), np.abs(i+4)) for i in x1234]
            yp2 = [np.minimum(np.abs(i-4), np.abs(i+4)) for i in xts1]
            plt.scatter(x1234, yp1)
            plt.scatter(xts1, yp2)
            plt.grid()
            plt.show()

    if(func == 'sup_test'):
            
            # Training partitions: 
            
            x1  = np.linspace(l1, h1, n1)
            x2  = np.linspace(l2, h2, n2)
            x3  = np.linspace(l3, h3, n3)
            x4  = np.linspace(l4, h4, n4)
            
            x12 = np.concatenate((x1,x2),axis=None)
            x34 = np.concatenate((x3,x4),axis=None)
            x1234 = np.concatenate((x12,x34),axis=None)

            y1 = np.array([np.minimum(np.exp(np.abs(i-4))-1, np.exp(np.abs(i+4))-1) for i in x1234])

            # Testing Partition: 
            
            xts1 = np.linspace(l5, h5, n5)

            y2 = np.array([np.minimum(np.exp(np.abs(i-4))-1, np.exp(np.abs(i+4))-1) for i in xts1])
          
            # Combining all the x and y together:
            
            yc  = np.concatenate((y1,y2),axis=None)
            xc  = np.concatenate((x1234,xts1),axis=None)
          


            df       = pd.DataFrame({'value':xc, 'total':yc})
            dfx      = pd.DataFrame(np.array(x1234).reshape(-1,1)).add_prefix('x_')
            dfy      = pd.DataFrame(y1.reshape(-1,1)).add_prefix('y_')
            dfx_ulb  = pd.DataFrame(np.array(xts1).reshape(-1,1)).add_prefix('x_')
            dfy_ulb  = pd.DataFrame(y2.reshape(-1,1)).add_prefix('y_')
            
            # plotting:
            
            yp1 = [np.minimum(np.exp(np.abs(i-4))-1, np.exp(np.abs(i+4))-1) for i in x1234]
            yp2 = [np.minimum(np.exp(np.abs(i-4))-1, np.exp(np.abs(i+4))-1) for i in xts1]
            sns.scatterplot(x1234, yp1)
            sns.scatterplot(xts1, yp2)
            plt.grid()
            plt.show()
#             plt.show()
            
    if(func == 'sub_test'):
                
            
            # Training partitions: 
            
            x1  = np.linspace(l1, h1, n1)
            x2  = np.linspace(l2, h2, n2)
            x3  = np.linspace(l3, h3, n3)
            x4  = np.linspace(l4, h4, n4)
            
            x12 = np.concatenate((x1,x2),axis=None)
            x34 = np.concatenate((x3,x4),axis=None)
            x1234 = np.concatenate((x12,x34),axis=None)
    
            y1 = np.array([np.minimum(np.log(np.abs(i-4)+1), np.log(np.abs(i+4)+1)) for i in x1234])    
            
            # Testing Partition: 
            
            xts1 = np.linspace(l5, h5, n5)
            
            y2 = np.array([np.minimum(np.log(np.abs(i-4)+1), np.log(np.abs(i+4)+1)) for i in xts1])
       
            
            # Combining all the x and y together:
            
            yc  = np.concatenate((y1,y2),axis=None)
            xc  = np.concatenate((x1234,xts1),axis=None)
          


            df       = pd.DataFrame({'value':xc, 'total':yc})
            dfx      = pd.DataFrame(np.array(x1234).reshape(-1,1)).add_prefix('x_')
            dfy      = pd.DataFrame(y1.reshape(-1,1)).add_prefix('y_')
            dfx_ulb  = pd.DataFrame(np.array(xts1).reshape(-1,1)).add_prefix('x_')
            dfy_ulb  = pd.DataFrame(y2.reshape(-1,1)).add_prefix('y_')
            
            # plotting:
            
            yp1 = [np.minimum(np.log(np.abs(i-4)+1), np.log(np.abs(i+4)+1)) for i in x1234]
            yp2 = [np.minimum(np.log(np.abs(i-4)+1), np.log(np.abs(i+4)+1)) for i in xts1]
            plt.scatter(x1234, yp1)
            plt.scatter(xts1, yp2)
            plt.grid()
            plt.show()
   
                
                
    return df,dfx,dfy,dfx_ulb,dfy_ulb,plt.show()











