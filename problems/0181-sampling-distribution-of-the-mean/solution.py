import numpy as np

def simulate_clt(num_samples: int, sample_size: int, distribution: str = 'uniform') -> float:
    """
    Compute the mean of sample means to demonstrate the sampling distribution.

    Args:
        num_samples: Number of independent samples to draw
        sample_size: Size of each sample
        distribution: 'uniform' (0,1) or 'exponential' (scale=1)

    Returns:
        Mean of the sample means (float)
    """
    # Your code here
    final_mean = 0
    for _ in range(num_samples):
        if distribution == 'uniform':
            m = np.random.uniform(0,1,sample_size).mean()
            final_mean +=m
            # print(m)
        if distribution == 'exponential':
            m = np.random.exponential(1,sample_size).mean()
            final_mean +=m
    
    return final_mean/num_samples