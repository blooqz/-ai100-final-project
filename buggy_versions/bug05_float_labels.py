"""
Bug Case 5: Labels cast to float instead of long
Modification: Changed labels.long() to labels.float() in training loop
"""
# In train_one_epoch():

# ORIGINAL:
# labels = labels.to(device).long()

# MODIFIED:
# labels = labels.to(device).float()

# Result: RuntimeError "expected scalar type Long but found Float"
# when computing CrossEntropyLoss. CE expects class indices as Long.
