def von_neumann(flips, p):
    fair_bits = []
    for i in range(0,len(flips)-1,2):
        if flips[i]==0 and flips[i+1]==1:
            fair_bits.append(0)
        
        if flips[i]==1 and flips[i+1]==0:
            fair_bits.append(1)
    
    Expected_flips = 1/(p*(1-p))
    return fair_bits, Expected_flips
        
        