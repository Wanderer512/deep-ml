import numpy as np

def monty_posterior(n_doors, chosen, opened, host):
    # host in {"knows", "random"}; doors numbered from 0
    # return list of n_doors posterior probabilities
    p = [1/n_doors for _ in range(n_doors)]

    p[chosen]=1/n_doors

    for j in opened:
        p[j] = 0 

    p_left = 1-p[chosen]
    n_left = n_doors - len(opened)-1

    opened
    for j in range(n_doors):
        if j not in opened and j!=chosen:
            p[j] = p_left/n_left  
    if host == 'knows':
        return p
    
    else:
        for j in range(n_doors):
            if j  not in opened:
                p[j] = 1/(n_doors-len(opened))  
            else:
                0
        return p
    pass
