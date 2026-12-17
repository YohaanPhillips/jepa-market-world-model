# ---- 1. Constants (each with a one-line comment: why this value) ----
# N_SECTORS, N_PER_SECTOR, N_STEPS, SEED
# sector_of: which sector each company belongs to
# V0: starting values, one per company
# SIGMA_MACRO, SIGMA_SECTOR
# beta, gamma, sigma: one number per company, all different

# ---- 2. Fast simulation: returns log-values, shape (steps, companies) ----

# ---- 3. Slow reference loop (same shocks, plain for-loop) ----

# ---- 4. Plot the value paths (use np.exp to get back to values) ----

# ---- 5. Checks ----
# a) same seed -> identical paths
# b) within-sector correlation > across-sector (np.corrcoef on step changes)
# c) fast version == slow loop (np.allclose)
# d) why can values never go negative? (one sentence, as a comment)