import numpy as np

def covariance_from_joint_pmf(x_values: list, y_values: list, joint_pmf: np.ndarray) -> float:
    """
    Compute the covariance of X and Y from their joint PMF.
    
    Args:
        x_values: List of possible values for X
        y_values: List of possible values for Y
        joint_pmf: 2D numpy array where joint_pmf[i][j] = P(X=x_values[i], Y=y_values[j])
    
    Returns:
        Covariance of X and Y as a float
    """
    # Your code here
    possible_vals_x = len(x_values)
    possible_vals_y = len(y_values)
    cov_x_y = 0
    E_XY = 0
    P_X = [sum([joint_pmf[i][j] for j in range(possible_vals_y)]) for i in range(possible_vals_x)]

    E_X = sum([x_values[i]*P_X[i] for i in range(possible_vals_x)])
    
    P_Y = [sum([joint_pmf[i][j] for i in range(possible_vals_x)]) for j in range(possible_vals_y)]
    E_Y = sum([y_values[i]*P_Y[i] for i in range(possible_vals_y)])

    for i in range(possible_vals_x):
        for j in range(possible_vals_y):
            E_XY+= x_values[i]*y_values[j]* joint_pmf[i][j]  
        
    cov_x_y = E_XY - E_X*E_Y
    return cov_x_y