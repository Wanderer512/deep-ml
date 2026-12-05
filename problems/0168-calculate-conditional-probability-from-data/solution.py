def conditional_probability(data, x, y):
    """
    Returns the probability P(Y=y|X=x) from list of (X, Y) pairs.
    Args:
      data: List of (X, Y) tuples
      x: value of X to condition on
      y: value of Y to check
    Returns:
      float: conditional probability, rounded to 4 decimal places
    """
    den, num = [0,0]
    for entry in data:
      if entry[0] == x:
        den+=1
        if entry[1] == y:
          num+=1
    return round(num/den, 4) if den!=0 else 0

