def my_rastrigin(x):
    s=pow(x[0:d],2)-10*np.cos(2*math.pi*x[0:d])
    y0 = s.sum()
    y=(10*d)+y0
    return y