import warnings
warnings.filterwarnings('ignore')
import os
import csv
import math
import numpy as np
import pandas as pd
import numpy.matlib as mat
from scipy.stats import norm
from scipy.stats import zscore
from heapq import nsmallest
from sklearn import metrics
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold

# Bulding RBF Surrogate Model 

class srgtOPT: 
    def __init__(self,SRG,P,T,FIT_Fn,RBF_type,RBF_c,RBF_usePolyPart):
        self.SRG = SRG
        self.P=P
        self.T=T
        self.FIT_Fn=FIT_Fn
        self.RBF_type=RBF_type
        self.RBF_c=RBF_c
        self.RBF_usePolyPart=RBF_usePolyPart
        
def RBF_setoption(*args): #6parameters 
    n=len(args)
    SRG='RBF'
    if(n==0):        
        P =[] 
        T = []     
        FIT_Fn =[]
        RBF_type= []
        RBF_c =[]
        RBF_usePolyPart = []
    elif(n==2):
        P =args[0]
        T =args[1]    
        FIT_Fn = 'rbf_build'
        RBF_type= 'C' #'MQ'
        RBF_c =0
        RBF_usePolyPart = 0
    else:
        P =args[0]
        T =args[1]    
        FIT_Fn = args[2]
        RBF_type= args[3]
        RBF_c = args[4]
        RBF_usePolyPart = args[5]
        
    srgt=srgtOPT(SRG,P,T,FIT_Fn,RBF_type,RBF_c,RBF_usePolyPart)   
    return srgt  

class Model:    
    def __init__(self,n,rbf_type,rbf_c,usePolyPart,Ytr):
        self.n = n
        self.rbf_type = rbf_type
        self.rbf_c=rbf_c
        self.poly=usePolyPart
        self.meanY=Ytr.mean()  
        self.coefs=[]
        
def RBF_Build(*args): #6parameters 
    import numpy as np

    nargin=len(args)
    if(nargin<2):
        print('Too few input arguments.')
    else:
        Xtr=args[0]
        Ytr=args[1]
        rbf_type=args[2]
        rbf_c=args[3]
        usePolyPart=args[4]
        verbose=args[5] 
        n=Xtr.shape[0]
        d=Xtr.shape[1]
        ny=Ytr.shape[0]
        dy=1#!Ytr.shape[1]
        
    if((n<2) or (d<1) or (ny!=n) or (dy!=1)):
        print('Wrong training data sizes')
    if(nargin<3):
        rbf_type='MQ'
    elif(nargin<4):
        rbf_c=1
    elif(nargin<5):
        usePolyPart=0
    elif(nargin<6):
        verbose=1
        
    model=Model(n,rbf_type,rbf_c,usePolyPart,Ytr)

    #calculate and transform distances between all the points in the training data
    import numpy.matlib as mat
    dist=np.zeros([n,n])
    if(model.rbf_type=='C'):
        if(verbose):
            print('Building RBF (Cubic) model...\n')
        for i in range(n):
            dist[i,i:n]=np.sqrt(np.sum((mat.repmat(Xtr[i,:],n-i,1)-Xtr[i:n,])**2,axis=1))**3+rbf_c**3
            dist[i+1:n,i]=dist[i, i+1:n]
        #print(dist)
        
    elif(model.rbf_type=='TPS'):
        if(verbose):
            print('Building RBF (thin plate spline) model...\n')
        for i in range(n): 
            for j in range(i,n,1):   
                dist[i,j]=sum((Xtr[i,:]-Xtr[j,:])**2)
                dist[i,j]=(dist[i,j]+rbf_c**2)*np.log10(np.sqrt(dist[i,j]+rbf_c**2))
                
            dist[i,i:n]=np.sum((mat.repmat(Xtr[i,:],n-i,1)-Xtr[i:n,] )**2,axis=1)
            dist[i,i:n]=(dist[i,i:n]+rbf_c**2)*np.log10(np.sqrt(dist[i,i:n]++rbf_c**2))
            dist[i+1:n,i]=dist[i, i+1:n]
            
    elif(model.rbf_type=='MQ'):
        if(verbose):
            print('Building RBF (multiquadric) model...\n')
        for i in range(n): 
            for j in range(i,n,1):
                dist[i,j]=np.sqrt(sum((Xtr[i,:]-Xtr[j,:])**2)+rbf_c**2)
                
            dist[i,i:n]=np.sqrt(np.sum((mat.repmat(Xtr[i,:],n-i,1)-Xtr[i:n,] )**2,axis=1)+rbf_c**2)
            dist[i+1:n,i]=dist[i, i+1:n]
        #print(dist)
    #print(dist)
    #print(Ytr-model.meanY)  
    #print(dist/(Ytr-model.meanY))
    #calculate the Coefficients 
    if(model.poly == 0):
        b=Ytr-model.meanY
        x,resid,rank,s=np.linalg.lstsq(dist,b)
        model.coefs=x
        
    elif(model.poly==2):
        n1=np.append(dist, np.ones((n, 1)),1)
        n2=np.append(n1,Xtr,1)
        n3=np.append(np.ones((n, 1)),Xtr,1).T
        n4=np.zeros((d+1,d+1))
        n5=np.append(n3,n4,1)
        A =np.concatenate((n2, n5), axis=0)
        eta= 0.00002
        temp = np.linalg.inv(A)
        B  =temp[0:n,0:n]
        e1 = (eta-1/eta) * np.eye(n,n)
        e2 = np.matmul(B.T,dist)
        e3 = np.matmul(e2,B)
        e4 = e1 - e3
        e5 = np.matmul(B.T,dist)
        e6 = np.matmul(e4,B)
        e7 = np.matmul(e5,Ytr)
        e  = np.linalg.solve(e4,e7) 
        ny =np.concatenate((Ytr+e,np.zeros((d+1))), axis=0)
        x,resid,rank,s=np.linalg.lstsq(A,ny)
        model.coefs=x

    else:
        n1=np.append(dist, np.ones((n, 1)),1)
        n2=np.append(n1,Xtr,1)
        n3=np.append(np.ones((n, 1)),Xtr,1).T
        n4=np.zeros((d+1,d+1))
        n5=np.append(n3,n4,1)
        A=np.concatenate((n2, n5), axis=0)
        ny=np.concatenate((Ytr,np.zeros((d+1))), axis=0)
        x,resid,rank,s=np.linalg.lstsq(A,ny)
        model.coefs=x
    
    return model #Model, time 

def RBF_predict(*args):
    
    nargin=len(args)
    if(nargin<3):
        print('Too few input arguments.')
    else:
        model=args[0]
        Xtr=args[1]
        Xq=args[2]
        if(model.n !=Xtr.shape[0]):
            print('The matrix Xtr should be the same matrix with which the model was built.')
        nq=Xq.shape[0]
        Yq=np.zeros([nq,1])
        dist=np.zeros([model.n,1])
        
        for t in range(nq):
            if(model.rbf_type=='C'):
                dist=np.sum((mat.repmat(Xq[t,:],model.n,1)-Xtr)**2,axis=1)
                dist=np.sqrt(dist+model.rbf_c**2)**3
                
            elif(model.rbf_type=='TPS'):
                for j in range(model.n):
                    dist[j]=sum((Xq[t,:]-Xtr[j,:])**2)
                    dist[j]= (dist[j]+model.rbf_c**2) * np.log10(np.sqrt(dist[j]+model.rbf_c**2))
                    
                dist = np.sum((mat.repmat(Xq[t,:],model.n,1)-Xtr)**2,axis=1)
                dist = (dist+model.rbf_c**2) * np.log10(np.sqrt(dist+model.rbf_c**2))
                
            elif(model.rbf_type=='MQ'):
                for j in range(model.n):
                    dist[j]=np.sqrt(sum((Xq[t,:]-Xtr[j,:])**2)+model.rbf_c**2)
                    
                dist=np.sqrt(np.sum((mat.repmat(Xq[t,:],model.n,1)-Xtr)**2,axis=1)+model.rbf_c**2)

            if(model.poly==0):
                y1=np.matmul(dist,model.coefs)
                Yq[t]=model.meanY+y1;
                
            else:
                n1=np.concatenate((dist,np.array([1])),axis=0)
                n2=np.concatenate((n1, np.array(Xq[t,:]).T), axis=0)
                n3=model.coefs.T
                Yq[t]=np.matmul(n3,n2);
                
        return Yq.T[0]
    
