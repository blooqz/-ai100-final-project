"""
Bug Case 9: Zero standard deviation in Normalize
Modification: Changed Normalize std from 0.5 to 0.0
"""
# In transform pipeline:

# ORIGINAL:
# transforms.Normalize((0.5,), (0.5,))

# MODIFIED:
# transforms.Normalize((0.5,), (0.0,))

# Result: Normalize divides by std, so every pixel becomes inf or nan.
# The first forward pass produces nan loss and the model never learns.
