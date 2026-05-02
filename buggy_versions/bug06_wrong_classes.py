"""
Bug Case 6: Wrong number of output classes
Modification: Changed final linear layer from 10 to 9 outputs
"""
# In FashionCNN.__init__():

# ORIGINAL:
# self.fc2 = nn.Linear(128, 10)

# MODIFIED:
# self.fc2 = nn.Linear(128, 9)

# Result: When a batch contains label 9 (the "Ankle boot" class),
# CrossEntropyLoss raises a CUDA assertion or IndexError because
# the target index is out of range for the 9-output logits.
