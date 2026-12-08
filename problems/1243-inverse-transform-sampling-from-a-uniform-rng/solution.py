import math

def inverse_transform_exponential(u_samples, rate):
    # u_samples: list of floats in [0, 1)
    # rate: positive float
    # return: list of floats
    logs = [-math.log(1-u_samples[i])/rate for i in range (len(u_samples))]
    return logs
    pass