import math

def chi_square_probability(x, k):
    """
    Calculate the probability density of x in a Chi-square distribution
    with k degrees of freedom.
    """
    # your code here
    if x==0 and k<=2:
        return float('inf')
    num = math.pow(x,(k/2)-1)*math.exp(-x/2)
    den = math.pow(2,k/2)*math.gamma(k/2)
    probability = num/den if den!=0 else inf
    return round(probability, 3)