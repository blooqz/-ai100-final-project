"""
Bug Case 1: Wrong loss function
Modification: Replaced nn.CrossEntropyLoss() with nn.MSELoss()
"""
# ... model and data loading code unchanged ...

# ORIGINAL line:
# criterion = nn.CrossEntropyLoss()

# MODIFIED line:
criterion = nn.MSELoss()

# Training crashes with RuntimeError because MSELoss expects targets
# with the same shape as outputs (batch, 10) but labels are (batch,).
