"""
Bug Case 7: Forgot model.eval() in evaluation
Modification: Removed model.eval() from evaluate()
"""
# In evaluate():

# ORIGINAL:
# def evaluate():
#     model.eval()
#     correct = 0
#     ...

# MODIFIED:
# def evaluate():
#     correct = 0
#     ...

# Result: Test accuracy is noisy and a few percent lower than expected.
# Dropout stays active during evaluation, randomly zeroing 25 percent
# of activations and giving inconsistent predictions.
