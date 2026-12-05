import numpy as np
def simulate_markov_chain(transition_matrix, initial_state, num_steps, rng = None):

    if rng is None:
        rng = np.random.default_rng(seed=42)
    result = []
    curr_state = initial_state
    choices = [i for i in range(len(transition_matrix))]
    result.append(curr_state)
    for _ in range(num_steps):
        
        curr_state = np.random.choice(choices, p=transition_matrix[curr_state])
        result.append(curr_state)
        
    return result