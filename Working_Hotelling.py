import warnings
warnings.filterwarnings('ignore')
import os
import csv
import math
import numpy as np
import pandas as pd
from IPython.display import display
import seaborn as sns
import scipy.stats as st
import numpy.matlib as mat
import plotly.express as px
import plotly.graph_objects as go



def WCB(dfx,dfx_ulb,y,y_ulb,f_hat,f_hatj,g,N,alpha,d,f_hatj_l_lin,f_hatj_l_sub,f_hatj_l_sup,f_hatj_l_lip):  

            
    x_h     = dfx_ulb     
    xtx     = np.dot(dfx.transpose(), dfx) ## x-transpose times x
    inv_xtx = np.linalg.inv(xtx)           ## inverse of x-transpose times x
    p       = np.dot(x_h,inv_xtx)      
    p       = np.dot(np.array(x_h.transpose()),p)
    
    MSE     = np.sqrt(sum((np.array(y) - np.array(f_hat))**2) / (N - 2))
    se      = np.sqrt(np.array(MSE) * p.var()) 
  
                                                                                                                                                                         
    alpha   = alpha                                                                                    
    W       = np.sqrt(2 * st.f.ppf(1 - alpha, d, N - d))

    wh_lower = []
    for val in f_hatj:
        wh_lower.append(val - (W * se))
    dict = {'f_hatj':f_hatj[0], 'WH':wh_lower[0], 'linear kernel':f_hatj_l_lin[0], 'true_y':y_ulb, 'Sublinear Kernel':f_hatj_l_sub[0], 'Superlinear Kernel':f_hatj_l_sup[0], 'Lipschitz':f_hatj_l_lip[0]}
    #dict = {'WH_l':wh_lower[0], 'f_hatj_l_lin':f_hatj_l_lin[0],'true_y':y_ulb}
    #dict = {'WH_l':wh_lower[0], 'f_hatj_l_sub':f_hatj_l_sub[0], 'true_y':y_ulb}
    #dict = {'WH_l':wh_lower[0], 'f_hatj_l_sup':f_hatj_l_sup[0], 'true_y':y_ulb}
    
    WorkingHoteling = pd.DataFrame(dict)
  
    # score of linear winning others:
    
    lsb1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lin[0]) < np.array(y_ulb), np.array(f_hatj_l_sub[0]) < np.array(y_ulb)), np.array(f_hatj_l_lin[0]) > np.array(f_hatj_l_sub[0])))
    lsb2 = sum(np.logical_and(np.array(f_hatj_l_lin[0]) < np.array(y_ulb), np.array(f_hatj_l_sub[0]) > np.array(y_ulb)))
    lsb3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lin[0]) > np.array(y_ulb), np.array(f_hatj_l_sub[0]) > np.array(y_ulb)), np.array(f_hatj_l_lin[0]) < np.array(f_hatj_l_sub[0])))
    
    lsp1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lin[0]) < np.array(y_ulb), np.array(f_hatj_l_sup[0]) < np.array(y_ulb)), np.array(f_hatj_l_lin[0]) > np.array(f_hatj_l_sup[0]))) 
    lsp2 = sum(np.logical_and(np.array(f_hatj_l_lin[0]) < np.array(y_ulb), np.array(f_hatj_l_sup[0]) > np.array(y_ulb)))
    lsp3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lin[0]) > np.array(y_ulb), np.array(f_hatj_l_sup[0]) > np.array(y_ulb)), np.array(f_hatj_l_lin[0]) < np.array(f_hatj_l_sup[0]))) 
    
    lwh1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lin[0]) < np.array(y_ulb), np.array(wh_lower[0])     < np.array(y_ulb)), np.array(f_hatj_l_lin[0]) > np.array(wh_lower[0])))     
    lwh2 = sum(np.logical_and(np.array(f_hatj_l_lin[0]) < np.array(y_ulb), np.array(wh_lower[0])     > np.array(y_ulb)))
    lwh3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lin[0]) > np.array(y_ulb), np.array(wh_lower[0])     > np.array(y_ulb)), np.array(f_hatj_l_lin[0]) < np.array(wh_lower[0])))     

    llp1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lin[0]) < np.array(y_ulb), np.array(f_hatj_l_lip[0]) < np.array(y_ulb)), np.array(f_hatj_l_lin[0]) > np.array(f_hatj_l_lip[0]))) 
    llp2 = sum(np.logical_and(np.array(f_hatj_l_lin[0]) < np.array(y_ulb), np.array(f_hatj_l_lip[0]) > np.array(y_ulb)))
    llp3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lin[0]) > np.array(y_ulb), np.array(f_hatj_l_lip[0]) > np.array(y_ulb)), np.array(f_hatj_l_lin[0]) < np.array(f_hatj_l_lip[0]))) 

    
    
    lsc = []
    lsb = lsb1 + lsb2 + lsb3
    lsp = lsp1 + lsp2 + lsp3
    lwh = lwh1 + lwh2 + lwh3
    llp = llp1 + llp2 + llp3
    print(lsb1)
    print(lsb2)
    print(lsb3)
    lsc.extend([np.nan,lsb,lsp,lwh,llp,np.sum([lsb,lsp,lwh,llp])])
      
    
    #score of sublinear winning others:
    
    sbl1  = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sub[0]) < np.array(y_ulb), np.array(f_hatj_l_lin[0]) < np.array(y_ulb)), np.array(f_hatj_l_sub[0]) > np.array(f_hatj_l_lin[0]))) 
    sbl2  = sum(np.logical_and(np.array(f_hatj_l_sub[0]) < np.array(y_ulb), np.array(f_hatj_l_lin[0]) > np.array(y_ulb)))
    sbl3  = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sub[0]) > np.array(y_ulb), np.array(f_hatj_l_lin[0]) > np.array(y_ulb)), np.array(f_hatj_l_sub[0]) < np.array(f_hatj_l_lin[0]))) 

    sbsp1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sub[0]) < np.array(y_ulb), np.array(f_hatj_l_sup[0]) < np.array(y_ulb)), np.array(f_hatj_l_sub[0]) > np.array(f_hatj_l_sup[0]))) 
    sbsp2 = sum(np.logical_and(np.array(f_hatj_l_sub[0]) < np.array(y_ulb), np.array(f_hatj_l_sup[0]) > np.array(y_ulb)))
    sbsp3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sub[0]) > np.array(y_ulb), np.array(f_hatj_l_sup[0]) > np.array(y_ulb)), np.array(f_hatj_l_sub[0]) < np.array(f_hatj_l_sup[0]))) 
    
    sbwh1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sub[0]) < np.array(y_ulb), np.array(wh_lower[0])     < np.array(y_ulb)), np.array(f_hatj_l_sub[0]) > np.array(wh_lower[0])))     
    sbwh2 = sum(np.logical_and(np.array(f_hatj_l_sub[0]) < np.array(y_ulb), np.array(wh_lower[0])     > np.array(y_ulb)))
    sbwh3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sub[0]) > np.array(y_ulb), np.array(wh_lower[0])     > np.array(y_ulb)), np.array(f_hatj_l_sub[0]) < np.array(wh_lower[0])))     
    
    sblp1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sub[0]) < np.array(y_ulb), np.array(f_hatj_l_lip[0]) < np.array(y_ulb)), np.array(f_hatj_l_sub[0]) > np.array(f_hatj_l_lip[0]))) 
    sblp2 = sum(np.logical_and(np.array(f_hatj_l_sub[0]) < np.array(y_ulb), np.array(f_hatj_l_lip[0]) > np.array(y_ulb)))
    sblp3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sub[0]) > np.array(y_ulb), np.array(f_hatj_l_lip[0]) > np.array(y_ulb)), np.array(f_hatj_l_sub[0]) < np.array(f_hatj_l_lip[0]))) 

    
    sbsc = []
    sbl  = sbl1  + sbl2  + sbl3
    sbsp = sbsp1 + sbsp2 + sbsp3
    sbwh = sbwh1 + sbwh2 + sbwh3
    sblp = sblp1 + sblp2 + sblp3
    
    sbsc.extend([sbl,np.nan,sbsp,sbwh,sblp,np.sum([sbl,sbsp,sbwh,sblp])])
    
    #score of superlinear winning others:
    
    spl1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sup[0]) < np.array(y_ulb), np.array(f_hatj_l_lin[0]) < np.array(y_ulb)), np.array(f_hatj_l_sup[0]) > np.array(f_hatj_l_lin[0])))
    spl2 = sum(np.logical_and(np.array(f_hatj_l_sup[0]) < np.array(y_ulb), np.array(f_hatj_l_lin[0]) > np.array(y_ulb)))
    spl3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sup[0]) > np.array(y_ulb), np.array(f_hatj_l_lin[0]) > np.array(y_ulb)), np.array(f_hatj_l_sup[0]) < np.array(f_hatj_l_lin[0])))

    spsb1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sup[0]) < np.array(y_ulb), np.array(f_hatj_l_sub[0]) < np.array(y_ulb)), np.array(f_hatj_l_sup[0]) > np.array(f_hatj_l_sub[0])))
    spsb2 = sum(np.logical_and(np.array(f_hatj_l_sup[0]) < np.array(y_ulb), np.array(f_hatj_l_sub[0]) > np.array(y_ulb)))
    spsb3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sup[0]) > np.array(y_ulb), np.array(f_hatj_l_sub[0]) > np.array(y_ulb)), np.array(f_hatj_l_sup[0]) < np.array(f_hatj_l_sub[0])))

    spwh1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sup[0]) < np.array(y_ulb), np.array(wh_lower[0])     < np.array(y_ulb)), np.array(f_hatj_l_sup[0]) > np.array(wh_lower[0])))    
    spwh2 = sum(np.logical_and(np.array(f_hatj_l_sup[0]) < np.array(y_ulb), np.array(wh_lower[0])     > np.array(y_ulb))) 
    spwh3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sup[0]) > np.array(y_ulb), np.array(wh_lower[0])     > np.array(y_ulb)), np.array(f_hatj_l_sup[0]) < np.array(wh_lower[0])))    

    splp1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sup[0]) < np.array(y_ulb), np.array(f_hatj_l_lip[0]) < np.array(y_ulb)), np.array(f_hatj_l_sup[0]) > np.array(f_hatj_l_lip[0])))
    splp2 = sum(np.logical_and(np.array(f_hatj_l_sup[0]) < np.array(y_ulb), np.array(f_hatj_l_lip[0]) > np.array(y_ulb)))
    splp3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_sup[0]) > np.array(y_ulb), np.array(f_hatj_l_lip[0]) > np.array(y_ulb)), np.array(f_hatj_l_sup[0]) < np.array(f_hatj_l_lip[0])))

    
    spsc = []
    spl  = spl1  + spl2  + spl3
    spsb = spsb1 + spsb2 + spsb3
    spwh = spwh1 + spwh2 + spwh3
    splp = splp1 + splp2 + splp3
    
    spsc.extend([spl,spsb,np.nan,spwh,splp,np.sum([spl,spsb,spwh,splp])])
    
    #score of wh winning others:
    
    whl1  = sum(np.logical_and(np.logical_and(np.array(wh_lower[0]) < np.array(y_ulb), np.array(f_hatj_l_lin[0]) < np.array(y_ulb)), np.array(wh_lower[0]) > np.array(f_hatj_l_lin[0]))) 
    whl2  = sum(np.logical_and(np.array(wh_lower[0]) < np.array(y_ulb), np.array(f_hatj_l_lin[0]) > np.array(y_ulb))) 
    whl3  = sum(np.logical_and(np.logical_and(np.array(wh_lower[0]) > np.array(y_ulb), np.array(f_hatj_l_lin[0]) > np.array(y_ulb)), np.array(wh_lower[0]) < np.array(f_hatj_l_lin[0]))) 

    whsb1 = sum(np.logical_and(np.logical_and(np.array(wh_lower[0]) < np.array(y_ulb), np.array(f_hatj_l_sub[0]) < np.array(y_ulb)), np.array(wh_lower[0]) > np.array(f_hatj_l_sub[0]))) 
    whsb2 = sum(np.logical_and(np.array(wh_lower[0]) < np.array(y_ulb), np.array(f_hatj_l_sub[0]) > np.array(y_ulb)))
    whsb3 = sum(np.logical_and(np.logical_and(np.array(wh_lower[0]) > np.array(y_ulb), np.array(f_hatj_l_sub[0]) > np.array(y_ulb)), np.array(wh_lower[0]) < np.array(f_hatj_l_sub[0]))) 

    whsp1 = sum(np.logical_and(np.logical_and(np.array(wh_lower[0]) < np.array(y_ulb), np.array(f_hatj_l_sup[0]) < np.array(y_ulb)), np.array(wh_lower[0]) > np.array(f_hatj_l_sup[0])))
    whsp2 = sum(np.logical_and(np.array(wh_lower[0]) < np.array(y_ulb), np.array(f_hatj_l_sup[0]) > np.array(y_ulb)))
    whsp3 = sum(np.logical_and(np.logical_and(np.array(wh_lower[0]) > np.array(y_ulb), np.array(f_hatj_l_sup[0]) > np.array(y_ulb)), np.array(wh_lower[0]) < np.array(f_hatj_l_sup[0])))

    whlp1 = sum(np.logical_and(np.logical_and(np.array(wh_lower[0]) < np.array(y_ulb), np.array(f_hatj_l_lip[0]) < np.array(y_ulb)), np.array(wh_lower[0]) > np.array(f_hatj_l_lip[0]))) 
    whlp2 = sum(np.logical_and(np.array(wh_lower[0]) < np.array(y_ulb), np.array(f_hatj_l_lip[0]) > np.array(y_ulb)))
    whlp3 = sum(np.logical_and(np.logical_and(np.array(wh_lower[0]) > np.array(y_ulb), np.array(f_hatj_l_lip[0]) > np.array(y_ulb)), np.array(wh_lower[0]) < np.array(f_hatj_l_lip[0]))) 

    whsc = []
    whl  = whl1  + whl2  + whl3
    whsb = whsb1 + whsb2 + whsb3
    whsp = whsp1 + whsp2 + whsp3
    whlp = whlp1 + whlp2 + whlp3
    
    whsc.extend([whl,whsb,whsp,np.nan,whlp,np.sum([whl,whsb,whsp,whlp])])
    
    #score of lipschitz winning others:
    
    lpl1 =  sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lip[0]) < np.array(y_ulb), np.array(f_hatj_l_lin[0]) < np.array(y_ulb)), np.array(f_hatj_l_lip[0]) > np.array(f_hatj_l_lin[0])))
    lpl2 =  sum(np.logical_and(np.array(f_hatj_l_lip[0]) < np.array(y_ulb), np.array(f_hatj_l_lin[0]) > np.array(y_ulb)))
    lpl3 =  sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lip[0]) > np.array(y_ulb), np.array(f_hatj_l_lin[0]) > np.array(y_ulb)), np.array(f_hatj_l_lip[0]) < np.array(f_hatj_l_lin[0])))

    lpsb1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lip[0]) < np.array(y_ulb), np.array(f_hatj_l_sub[0]) < np.array(y_ulb)), np.array(f_hatj_l_lip[0]) > np.array(f_hatj_l_sub[0])))
    lpsb2 = sum(np.logical_and(np.array(f_hatj_l_lip[0]) < np.array(y_ulb), np.array(f_hatj_l_sub[0]) > np.array(y_ulb)))
    lpsb3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lip[0]) > np.array(y_ulb), np.array(f_hatj_l_sub[0]) > np.array(y_ulb)), np.array(f_hatj_l_lip[0]) < np.array(f_hatj_l_sub[0])))

    lpsp1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lip[0]) < np.array(y_ulb), np.array(f_hatj_l_sup[0]) < np.array(y_ulb)), np.array(f_hatj_l_lip[0]) > np.array(f_hatj_l_sup[0])))
    lpsp2 = sum(np.logical_and(np.array(f_hatj_l_lip[0]) < np.array(y_ulb), np.array(f_hatj_l_sup[0]) > np.array(y_ulb)))
    lpsp3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lip[0]) > np.array(y_ulb), np.array(f_hatj_l_sup[0]) > np.array(y_ulb)), np.array(f_hatj_l_lip[0]) < np.array(f_hatj_l_sup[0])))

    lpwh1 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lip[0]) < np.array(y_ulb), np.array(wh_lower[0])     < np.array(y_ulb)), np.array(f_hatj_l_lip[0]) > np.array(wh_lower[0])))    
    lpwh2 = sum(np.logical_and(np.array(f_hatj_l_lip[0]) < np.array(y_ulb), np.array(wh_lower[0])     > np.array(y_ulb)))
    lpwh3 = sum(np.logical_and(np.logical_and(np.array(f_hatj_l_lip[0]) > np.array(y_ulb), np.array(wh_lower[0])     > np.array(y_ulb)), np.array(f_hatj_l_lip[0]) < np.array(wh_lower[0])))    

    
    lpsc = []
    lpl  = lpl1  + lpl2  + lpl3
    lpsb = lpsb1 + lpsb2 + lpsb3
    lpsp = lpsp1 + lpsp2 + lpsp3
    lpwh = lpwh1 + lpwh2 + lpwh3
    
    lpsc.extend([lpl,lpsb,lpsp,lpwh,np.nan,np.sum([lpl,lpsb,lpsp,lpwh])])
    
    
    cmp_matrix1 = pd.DataFrame({'Linear': lsc,'Sublinear': sbsc,'Superlinear': spsc,'Working-Hotelling': whsc, 'Lipschitz': lpsc })
    # New column to be added
    new_col = ['Linear', 'Sublinear', 'Superlinear', 'Working-Hotelling', 'Lipschitz', 'Total']
    cmp_matrix1.insert(loc = 0, column = '', value = new_col)
    
    
    dfp = WorkingHoteling.reset_index().melt('index', var_name='cols',  value_name='vals')
    rsplot = sns.catplot(x="index", y="vals", hue='cols', data=dfp, kind='point')
    
 
    
    df = cmp_matrix1.T
    df.loc['Total'] = [np.sum([sbl,spl,whl,lpl]),np.sum([lsb,spsb,whsb,lpsb]),np.sum([lsp,sbsp,whsp,lpsp]),np.sum([lwh,sbwh,spwh,lpwh]),np.sum([llp,sblp,splp,whlp]),np.nan] 
    with pd.option_context('expand_frame_repr', False):
        display(df) 
        df.to_clipboard()
#         fig1 = px.line(dfp, x=dfp.columns[0], y=dfp.vals, color=dfp.cols)
#         fig1.show()
    

#     return WorkingHoteling.plot(figsize=(20, 10))
    return df, rsplot.fig.set_size_inches(30,15),dfp
    