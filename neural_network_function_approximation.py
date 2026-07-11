"""
===========================================================
Neural Network Function Approximation using PyTorch

Author:
    Sanjeeb Bashyal

Description:
    This project demonstrates how a feedforward neural
    network learns a mathematical function from data.

Target Function:
    y = x²

Topics Covered:
1. Neural Networks
2. Linear Layers
3. Activation Functions
4. Forward Propagation
5. Loss Function
6. Backpropagation
7. Adam Optimizer
8. Function Approximation
9. Scientific Visualization

This project is part of my MSc Physics studies,
where I am learning Computational Physics,
Scientific Computing, and Machine Learning using PyTorch.
===========================================================
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ===========================================================
# Training Data for Function Approximation
# ===========================================================

x = torch.linspace(-2, 2, 100).view(-1, 1)
# Here x has values from -2 to 2 with 100 points
# .view() is used to reshape the tensor. It gives 100 rows and 1 column
# Target function
y = x ** 2

# ===========================================================
# Neural Network
# ===========================================================

class NeuralNetwork(nn.Module):
    # nn.module is a base class for all neural networks
    def __init__(self):
    # __init__ is a constructor of the class. self is a reference to the current instance
        super().__init__()
    # super() is used to call the constructor of the parent class
        self.network = nn.Sequential(
            # nn.Sequential is a container for a sequence of layers
            nn.Linear(1, 20),
            # nn.Linear is a linear layer with 1 input and 20 output features
            nn.Tanh(),
            #nn.Tanh is a hyperbolic tangent activation function
            nn.Linear(20, 20),
            # nn.Linear is a linear layer with 20 input and 20 output features
            nn.Tanh(),
            # nn.Tanh is a hyperbolic tangent activation function
            nn.Linear(20, 1)
            # nn.Linear is a linear layer with 20 input and 1 output features
        )

    def forward(self, x):
    # forward is a method that defines the forward pass of the network
        return self.network(x)
    # return the output of the network
# Create model
model = NeuralNetwork()
# model is an instance of the NeuralNetwork class
# ===========================================================
# Loss Function and Optimizer
# ===========================================================

criterion = nn.MSELoss()
# nn.MSELoss is a mean squared error loss function
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)
# torch.optim.Adam is a stochastic gradient descent optimizer
# model.parameters() returns the parameters of the model
# lr is the learning rate

# ===========================================================
# Training
# ===========================================================

epochs = 1000
# number of epochs
print("="*60)
print("Training Neural Network")
print("="*60)

for epoch in range(epochs):
    # loop over the dataset multiple times
    prediction = model(x)
    # prediction is the output of the model
    loss = criterion(prediction, y)
    # loss is the loss function during training
    optimizer.zero_grad()
    # zero the gradients
    loss.backward()
    # loss.backward() computes the gradient of the loss with respect to the model parameters
    optimizer.step()
    # optimizer.step() updates the model parameters
    if (epoch + 1) % 100 == 0:
        # print the loss every 100 epochs
        print(
            f"Epoch {epoch+1:4d} | " # This is to print the epoch number
            f"Loss = {loss.item():.8f}" # This is to print the loss
        )

# ===========================================================
# Prediction
# ===========================================================

with torch.no_grad():
    # torch.no_grad() is used to disable gradient computation
    prediction = model(x)
    # prediction is the output of the model
# ===========================================================
# Verification
# ===========================================================

print("\n" + "="*60)
print("Verification")
print("="*60)

mse = torch.mean((prediction - y)**2)
# mse is the mean squared error of the prediction
print(f"Mean Squared Error = {mse.item():.8f}")
# This is to print the mean squared error with 8 decimal places
# Predict y when x = 1.5

test = torch.tensor([[1.5]])
# test is a tensor with 1 row and 1 column
with torch.no_grad():
# torch.no_grad() is used to disable gradient computation
    predicted = model(test)
# predicted is the output of the model
actual = 1.5**2
# actual is the actual value
print(f"\nInput x = 1.5")
print(f"Neural Network Prediction = {predicted.item():.6f}")
print(f"Actual Value             = {actual:.6f}")

# ===========================================================
# Plot
# ===========================================================

plt.figure(figsize=(8,6))
# figsize is the size of the figure
plt.plot(
    x.numpy(), # This is to convert the tensor to numpy array
    y.numpy(), # This is to convert the tensor to numpy array
    label="Actual Function: y = x²", # This is to add a label to the plot
    linewidth=2 # This is to set the width of the line
)

plt.plot(  # This is to plot the prediction
    x.numpy(), # This is to convert the tensor to numpy array
    prediction.numpy(), # This is to convert the tensor to numpy array
    "--", # This is to set the style of the line
    linewidth=2, # This is to set the width of the line
    label="Neural Network Prediction" # This is to add a label to the plot
)

plt.xlabel("x", fontsize=12) # This is to add a label to the x-axis with font size 12
plt.ylabel("y", fontsize=12) # This is to add a label to the y-axis with font size 12

plt.title(  #This is to add a title to the plot
    "Neural Network Function Approximation",
    fontsize=14,
    fontweight="bold"
)

plt.grid(True) # This is to add a grid to the plot
plt.legend()   # This is to add a legend to the plot
plt.tight_layout() # This is to adjust the layout
plt.show() # This is to show the plot
