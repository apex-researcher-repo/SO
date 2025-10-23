def Holder(x):
    a1=pow(x[:1],2)
    a2=pow(x[1:],2)
    a3=np.array(a1)+np.array(a2)
    a=np.abs(1-np.sqrt(a3/np.pi))
    b1=np.sin(np.array(x[:1])*(math.pi/180))*np.cos(np.array(x[1:])*(math.pi/180))
    b=np.abs((b1)*np.exp(a))
    return -b