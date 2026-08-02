# Fraud Detection 
## Project Overview

This project aims to build a deep Multi-Layer Perceptron (MLP) that processes highly imbalanced transaction vectors, uses Focal Loss function. Uses XX for custom class weighting to handle class imbalance, and outputs a continuous fraud probability score between 0 and 1.

## Dataset chosen 
The dataset used is: https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset?resource=download 

The dataset contains the records of financial transactions for fraud detection.
Some of these records were flagged false by existing algorithms.

* CASH-IN: is the process of increasing the balance of
account by paying in cash to a merchant.

* CASH-OUT: is the opposite process of CASH-IN, it
means to withdraw cash from a merchant which decreases
the balance of the account.

* DEBIT: is similar process than CASH-OUT and involves sending the money from the mobile money service
to a bank account.

* PAYMENT: is the process of paying for goods or services to merchants which decreases the balance of the account and increases the balance of the receiver.

* TRANSFER: is the process of sending money to another user of the service through the mobile money platform

## Features
* Data preprocessing and feature standardization
* Multi-Layer Perceptron (MLP) architecture
* Handling class imbalance using Focal Loss
* Weight initialization using He Initialization
* Activation functions-
* Adam optimizer
* Precision-Recall AUC evaluation, Confusion Matrix, Precision, Recall and F1-Score
* Learning curve visualization

## Forward Propagation

During forward propagation:
* Input features are passed to the first hidden layer.
* Each neuron computes a weighted sum of its inputs.
* A bias term is added.
* The activation function determines whether the neuron should be activated.
* The output becomes the input for the next layer.

This process continues until the final prediction is produced.

## Backpropagation

Backpropagation is the process of minimizing the loss function by updating the network weights.

Each weight is updated using Gradient Descent:

New Weight = Old Weight − Learning Rate × Gradient

Where the gradient represents the derivative of the loss with respect to each weight.

## Activation Functions

Activation functions introduce non-linearity into the neural network, allowing it to learn complex patterns.

1. ReLu

Essentially a function to simplify the image
f(x) = max(0,x)

**Advantages**
* Computationally fast

**Disadvantage**
Dying ReLu problem→ If the neuron keeps getting negative values it may go into a steady state which might make the neuron inactive. Can be if the learning rate is too high or in deeper networks. 

**Solution**: Smaller learning rate, leaky ReLu

2. Leaky ReLU
Leaky ReLU avoids the Dying ReLU Problem, where neurons become permanently inactive due to consistently negative inputs.

f(x)=max(αx,x)

**Advantages**

* Prevents inactive neurons
* Faster convergence
* Suitable for deep networks

3. GELU (Gaussian Error Linear Unit)

GELU smoothly activates neurons based on the probability that an input should pass through.

Unlike ReLU, negative values are not completely discarded.

**Advantages**

* Smooth activation curve
* Better gradient flow
* Improved learning for deeper architectures

**Disadvantages**
* Computationally more expensive
* Slightly slower training
* Loss Functions

## Focal Loss

The dataset is highly imbalanced. Instead of treating every sample equally, Focal Loss focuses training on difficult examples.
Easy samples contribute less to the loss while hard samples receive greater importance.

**Advantages**

* Handles class imbalance effectively
* Prevents the model from being dominated by majority-class samples
* Improves minority-class detection

## Adam (Adaptive Moment Estimation)
It combines:
Momentum
RMSProp

It maintains:
Moving average of gradients
Moving average of squared gradients

**Advantages**

* Adaptive learning rates
* Faster convergence
* Stable training
* Minimal hyperparameter tuning

Adam is used as the optimizer in this project.

## Weight Initialization
Proper weight initialization improves convergence and prevents unstable gradients.

**He Initialization:** He Initialization is specifically designed for ReLU-based activation functions.
It preserves activation variance throughout the network and helps prevent vanishing gradients.

Used in this project.

## Evaluation
* Precision
* Recall
* F1-Score
* Confusion Matrix
* ROC-AUC
* Precision-Recall AUC (PR-AUC)

## Technologies Used
Python
PyTorch
NumPy
Scikit-learn
Matplotlib

## Author 
Reva Kulkarni 
