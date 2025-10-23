def my_shubert(x):
    for i in range(1,5):
        y = (i * np.cos((i+1)*x[:1]+i).sum())*(i * np.cos((i+1)*x[1:]+i).sum())
    return y 