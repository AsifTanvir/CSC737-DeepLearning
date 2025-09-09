from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from mlp import MLP, ce_loss, training_validation_loss

net = MLP(
    linear_1_in_features=2,
    linear_1_out_features=20,
    g_function1='sigmoid',
    linear_2_in_features=20,
    linear_2_out_features=5,
    g_function2='sigmoid'
)
x = torch.randn(10, 2)
y = (torch.randn(10, 5) < 0.5) * 1.0

# This is just one pass
net.clear_grad_and_cache()
y_hat = net.forward(x)
L, dLdy_hat = ce_loss(y, y_hat)
net.backward(dLdy_hat)

#------------------------------------------------
# compare the result with autograd
net_autograd = nn.Sequential(
    OrderedDict([
        ('linear1', nn.Linear(2, 20)),
        ('sigmoid1', nn.Sigmoid()),
        ('linear2', nn.Linear(20, 5)),
        ('sigmoid2', nn.Sigmoid()),
    ])
)
net_autograd.linear1.weight.data = net.parameters['W1']
net_autograd.linear1.bias.data = net.parameters['b1']
net_autograd.linear2.weight.data = net.parameters['W2']
net_autograd.linear2.bias.data = net.parameters['b2']

y_hat_autograd = net_autograd(x)

L_autograd = torch.nn.BCELoss()(y_hat_autograd, y)

net_autograd.zero_grad()
L_autograd.backward()

print((net_autograd.linear1.weight.grad.data - net.grads['dLdW1']).norm() < 1e-3)
print((net_autograd.linear1.bias.grad.data - net.grads['dLdb1']).norm() < 1e-3)
print((net_autograd.linear2.weight.grad.data - net.grads['dLdW2']).norm() < 1e-3)
print((net_autograd.linear2.bias.grad.data - net.grads['dLdb2']).norm()< 1e-3)
#------------------------------------------------

## Test classification for random data and for different activation functions

# Function for plotting
def line_plotting(array_2d, labels):
    for i in range(len(array_2d)):
        plt.plot(array_2d[i], label=labels[i])
        plt.xlabel("Number of Iterations")
        plt.ylabel("Loss")

    plt.legend()
    plt.show()

# Initialization
num_features, num_mid_neurons, num_mid_neurons_2, num_outputs = 2, 20, 10, 5
num_training_instances, num_validation_instances = 1200, 300
learning_rate = 0.01

# Training and validation instances generated from normal distribution
x_training = torch.randn(num_training_instances, num_features)
y_training = (torch.randn(num_training_instances, num_outputs) < 0.5) * 1.0

x_validation = torch.randn(num_validation_instances, num_features)
y_validation = (torch.randn(num_validation_instances, num_outputs) < 0.5) * 1.0

# Initialize plotting data and labels
data = []
labels = []


# ---------------------------------------
## 1. How the different activation functions affect the weight updates in 3 layer architecture
# ---------------------------------------

## sigmoid at both output and hidden layer
net1 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=num_mid_neurons,
    g_function1='sigmoid',
    linear_2_in_features=num_mid_neurons,
    linear_2_out_features=num_outputs,
    g_function2='sigmoid',
    learning_rate= learning_rate
)

# Getting training and validation losses from net1
data = training_validation_loss(net1, x_training, y_training, x_validation, y_validation )
labels = ["Training error (sigmoid & sigmoid)", "Validation error (sigmoid & sigmoid)"]

line_plotting(data, labels)

## sigmoid at output and relu at hidden layer
net2 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=num_mid_neurons,
    g_function1='relu',
    linear_2_in_features=num_mid_neurons,
    linear_2_out_features=num_outputs,
    g_function2='sigmoid',
    learning_rate = learning_rate
)

# Getting training and validation losses from net2
data = training_validation_loss(net2, x_training, y_training, x_validation, y_validation )
labels = ["Training error (relu & sigmoid)", "Validation error (relu & sigmoid)"]

line_plotting(data, labels)

# # relu at boyh layer
# not getting any plots for this one
net3 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=num_mid_neurons,
    g_function1='relu',
    linear_2_in_features=num_mid_neurons,
    linear_2_out_features=num_outputs,
    g_function2='relu',
    learning_rate = learning_rate
)

# Getting training and validation losses from net3
data = training_validation_loss(net3, x_training, y_training, x_validation, y_validation )
labels = ["Training error (relu & relu)", "Validation error (relu & relu)"]

line_plotting(data, labels)

# ---------------------------------------
## 2. How the different activation functions affect the weight updates in 4 layer architecture
# ---------------------------------------

# sigmoid at all the layers
net4 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=num_mid_neurons,
    g_function1='sigmoid',
    linear_2_in_features=num_mid_neurons,
    linear_2_out_features=num_mid_neurons_2,
    g_function2='sigmoid',
    linear_3_in_features= num_mid_neurons_2,
    linear_3_out_features= num_outputs,
    g_function3= 'sigmoid',
    learning_rate = learning_rate
)

# Getting training and validation losses from net4
data = training_validation_loss(net4, x_training, y_training, x_validation, y_validation )
labels = ["Training error (sigmoid & sigmoid & sigmoid)", "Validation error (sigmoid & sigmoid & sigmoid)"]

line_plotting(data, labels)


## relu at hidden layers and sigmoid at hidden and output layers
net5 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=num_mid_neurons,
    g_function1='relu',
    linear_2_in_features=num_mid_neurons,
    linear_2_out_features=num_mid_neurons_2,
    g_function2='sigmoid',
    linear_3_in_features= num_mid_neurons_2,
    linear_3_out_features= num_outputs,
    g_function3= 'sigmoid',
    learning_rate = learning_rate
)

# Getting training and validation losses from net1
data = training_validation_loss(net5, x_training, y_training, x_validation, y_validation )
labels = ["Training error (relu & sigmoid & sigmoid)", "Validation error (relu & sigmoid & sigmoid)"]

line_plotting(data, labels)

# # sigmoid and relu at different layers
net7 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=num_mid_neurons,
    g_function1='relu',
    linear_2_in_features=num_mid_neurons,
    linear_2_out_features=num_mid_neurons_2,
    g_function2='relu',
    linear_3_in_features= num_mid_neurons_2,
    linear_3_out_features= num_outputs,
    g_function3= 'sigmoid',
    learning_rate = learning_rate
)

# Getting training and validation losses from net1
data = training_validation_loss(net7, x_training, y_training, x_validation, y_validation )
labels = ["Training error (relu & relu & sigmoid)", "Validation error (relu & relu & & sigmoid)"]

line_plotting(data, labels)

#  relu at all the layers
# not getting any plots 
net8 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=num_mid_neurons,
    g_function1='relu',
    linear_2_in_features=num_mid_neurons,
    linear_2_out_features=num_mid_neurons_2,
    g_function2='relu',
    linear_3_in_features= num_mid_neurons_2,
    linear_3_out_features= num_outputs,
    g_function3= 'relu',
    learning_rate = learning_rate
)

# Getting training and validation losses from net1
data = training_validation_loss(net8, x_training, y_training, x_validation, y_validation )
labels = ["Training error (relu & relu & relu)", "Validation error (relu & relu & & relu)"]

line_plotting(data, labels)

# ---------------------------------------
## 3. How the number of layers compares with number of neurons?
# ---------------------------------------

neuron_data = []
neuron_label = []

#  relu and sigmoid at all the layers
net9 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=10,
    g_function1='relu',
    linear_2_in_features=10,
    linear_2_out_features=num_outputs,
    g_function2='sigmoid',
    learning_rate = learning_rate
)

# Getting training and validation losses from net1
neuron_data.extend( training_validation_loss(net9, x_training, y_training, x_validation, y_validation))
neuron_label.extend(["Training error (relu & sigmoid)", "Validation error ( relu & sigmoid)"])

#  relu and sigmoid at all the layers
net10 = MLP(
    linear_1_in_features=num_features,
    linear_1_out_features=5,
    g_function1='relu',
    linear_2_in_features=5,
    linear_2_out_features=5,
    g_function2='relu',
    linear_3_in_features= 5,
    linear_3_out_features= num_outputs,
    g_function3= 'sigmoid',
    learning_rate = learning_rate
)

# Getting training and validation losses from net1
neuron_data.extend( training_validation_loss(net10, x_training, y_training, x_validation, y_validation))
neuron_label.extend(["Training error (relu & relu & sigmoid)", "Validation error ( relu & relu & sigmoid)"])

line_plotting(neuron_data, neuron_label)
