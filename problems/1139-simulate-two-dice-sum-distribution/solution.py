import math
import numpy as np
def simulate_dice_sum(num_rolls, seed=0):
    rng = np.random.RandomState(seed)

    d1 = rng.randint(1,7, size=num_rolls)

    d2 = rng.randint(1,7, size=num_rolls)

    total = d1+d2

    counts = np.bincount(total, minlength=13)[2:13]

    emp = counts / num_rolls


    theo = np.array([(6-abs(s-7))/36 for s in range(2,13)])

    return emp, theo