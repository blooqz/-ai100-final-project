"""
Bug Case 2: Missing flatten before fully-connected layer
Modification: Deleted the x.view() flatten line in forward()
"""
# Inside FashionCNN.forward():

# ORIGINAL:
# x = self.pool(F.relu(self.conv2(x)))
# x = x.view(x.size(0), -1)
# x = self.dropout(x)

# MODIFIED (removed the flatten):
# x = self.pool(F.relu(self.conv2(x)))
# x = self.dropout(x)

# Result: RuntimeError on fc1 because input is 4D (batch, 64, 7, 7)
# but Linear expects 2D (batch, features).
