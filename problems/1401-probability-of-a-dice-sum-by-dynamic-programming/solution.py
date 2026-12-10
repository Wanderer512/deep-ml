def dice_sum_ways(n, sides=6):
    # TODO: dp over dice: ways[j] = sum_f ways_prev[j - f]; integers only; keys n .. n*sides
    possible_outputs = sides*n
    ways = [[0 for _ in range(possible_outputs)] for _ in range(n)]

    for i in range(sides):
        ways[0][i]=1

    for i in range(1,n):
        for j in range(1,sides*n):

            mx = min(sides, j)
            for f in range(1,1+mx):
                ways[i][j]+=ways[i-1][j-f]

    ways_dict={}
    for j in range(sides*n):
        if ways[n-1][j]:
            ways_dict[j+1]=ways[n-1][j] 
    return ways_dict


def dice_sum_probability(n, m, sides=6):
    # TODO: ways[m] / sides**n as a float, 0.0 when m is out of range
    ways = dice_sum_ways(n, sides)
    if m not in ways.keys():
        return float(0)
    
    return ways[m]/sides**n


def dice_sum_probability_at_least(n, m, sides=6):
    # TODO: probability the sum is >= m
    ways = dice_sum_ways(n, sides)
    return sum([ways[i]/sides**n for i in range(m,n*sides+1)])
