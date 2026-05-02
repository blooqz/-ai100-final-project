"""
Bug Case 3: Missing optimizer.zero_grad()
Modification: Removed the zero_grad call in the training loop.
"""
# ORIGINAL:
# optimizer.zero_grad()
# outputs = model(images)
# loss = criterion(outputs, labels)
# loss.backward()
# optimizer.step()

# MODIFIED:
# outputs = model(images)
# loss = criterion(outputs, labels)
# loss.backward()
# optimizer.step()

# Result: Gradients accumulate from previous batches. Loss decreases
# erratically and final accuracy is much lower than baseline.
