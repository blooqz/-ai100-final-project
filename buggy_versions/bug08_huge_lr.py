"""
Bug Case 8: Learning rate way too large
Modification: Changed lr from 0.001 to 1.0
"""
# ORIGINAL:
# optimizer = optim.Adam(model.parameters(), lr=0.001)

# MODIFIED:
# optimizer = optim.Adam(model.parameters(), lr=1.0)

# Result: After one or two batches the loss becomes nan and accuracy
# drops to roughly 10 percent (random guessing for 10 classes).
