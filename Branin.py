def my_branin(x):
    y = a * pow(x[1:] - (b * (x[:1]**2)) + (c * x[:1]) - r,2) + (s * (1 - t) * np.cos(x[:1])) + s
    return y

a = 1
b = 5.1/4*(math.pi**2)
c = 5/(math.pi)
r = 6
s = 10
t = 1/(8*math.pi)