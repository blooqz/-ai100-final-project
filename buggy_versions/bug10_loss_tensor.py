"""
Bug Case 10: Accumulating loss as a tensor (memory leak)
Modification: Removed .item() so total_loss holds tensors
"""
# In train_one_epoch():

# ORIGINAL:
# total_loss += loss.item()

# MODIFIED:
# total_loss += loss

# Result: Each iteration keeps the full computation graph alive
# because total_loss still has gradient history. After enough batches
# the GPU runs out of memory or training slows to a crawl.
