def estimate(ratings, asked_chances, wanted_chances):
    total = 0
    for i in range(len(ratings)):
        weight = wanted_chances[i] / asked_chances[i]
        total += weight * ratings[i]
    return total / len(ratings)