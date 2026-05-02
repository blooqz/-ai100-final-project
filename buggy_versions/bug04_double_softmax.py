"""
Bug Case 4: Softmax applied before CrossEntropyLoss
Modification: Added F.softmax to the model output
"""
# Inside FashionCNN.forward():

# ORIGINAL:
# x = F.relu(self.fc1(x))
# x = self.fc2(x)
# return x

# MODIFIED:
# x = F.relu(self.fc1(x))
# x = self.fc2(x)
# x = F.softmax(x, dim=1)
# return x

# Result: Training "runs" but loss decreases very slowly and accuracy
# stays around 30 to 40 percent. CrossEntropyLoss already applies
# log_softmax internally, so applying softmax first means we are doing
# log_softmax(softmax(x)) which gives almost flat gradients.
