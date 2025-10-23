def CTF(x):
    a1=pow(x[:1],2)
    a2=pow(x[1:],2)
    a3=np.array(a1)+np.array(a2)
    a=np.abs(100-np.sqrt(a3/np.pi))
    b1=np.sin(np.array(x[:1])*(math.pi/180))*np.sin(np.array(x[1:])*(math.pi/180))
    b=np.abs((b1)*np.exp(a))+1
    c=-0.0001*np.array(pow(b,0.1))
    return c
