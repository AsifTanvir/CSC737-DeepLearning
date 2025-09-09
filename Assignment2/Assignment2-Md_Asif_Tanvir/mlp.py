import torch

# Activation functions and their derivatives
def relu(x):
    return torch.maximum(torch.tensor(0.0), x)

def relu_derivative(x):
    # Derivative of ReLU is 1 where x > 0, else 0
    return (x > 0).float()

def sigmoid(x):
    return 1 / (1 + torch.exp(-x))

def sigmoid_derivative(x):
    # Derivative of sigmoid is sigmoid(x) * (1 - sigmoid(x))
    sigmoid_x = 1 / (1 + torch.exp(-x))
    return sigmoid_x * (1 - sigmoid_x)

# Dictionary to map activation names to functions and derivatives
activation_functions = {
    'relu': (relu, relu_derivative),
    'sigmoid': (sigmoid, sigmoid_derivative)
}

class MLP:
    def __init__(
        self,
        linear_1_in_features,
        linear_1_out_features,
        g_function1,
        linear_2_in_features,
        linear_2_out_features,
        g_function2,
        linear_3_in_features=None,
        linear_3_out_features=None,
        g_function3=None,
        learning_rate = 1
    ):
        """
        Args:
            linear_1_in_features: the number of in features of first linear layer
            linear_1_out_features: the number of out features of first linear layer
            linear_2_in_features: the number of in features of second linear layer
            linear_2_out_features: the number of out features of second linear layer
            g_function1: string for the activation function at hidden layer: relu | sigmoid 
            g_function2: string for the activation function at 2nd hidden/output layer: relu | sigmoid 
            learning_rate: number value of the learning rate to update weights
        """
        self.learning_rate = learning_rate

        #store all the activations as an array for better accessing
        self.activations = []

        # currently it is initialized using random number generator from gaussian with 0 mean and 1 variance 
        # need to be changed based on the choice of activation function provided

        # For ReLu activations, using HE initializations for the weights where variance = sqrt(2/n). For the other activations, it remains as random numbers
        std1 = 1
        std2 = 1
        std3 = 1

        if g_function1 == 'relu':
            std1 = (2 / linear_1_out_features) ** 0.5
        if g_function2 == 'relu':
            std2 = (2 / linear_2_out_features) ** 0.5
        if g_function3 == 'relu':
            std1 = (2 / linear_3_out_features) ** 0.5
        
        if g_function3 is None:
            # Three layer model
            self.num_layers = 3
            self.parameters = dict(
                W1 = torch.randn(linear_1_out_features, linear_1_in_features) * std1,
                b1 = torch.randn(linear_1_out_features),
                W2 = torch.randn(linear_2_out_features, linear_2_in_features) * std2,
                b2 = torch.randn(linear_2_out_features),
            )
            self.grads = dict(
                dLdW1 = torch.zeros(linear_1_out_features, linear_1_in_features),
                dLdb1 = torch.zeros(linear_1_out_features),
                dLdW2 = torch.zeros(linear_2_out_features, linear_2_in_features),
                dLdb2 = torch.zeros(linear_2_out_features),
            )
            self.activations = [activation_functions[g_function1], activation_functions[g_function2]]
        else:
            # Four layer model
            self.num_layers = 4
            self.parameters = dict(
                W1 = torch.randn(linear_1_out_features, linear_1_in_features) * std1,
                b1 = torch.randn(linear_1_out_features),
                W2 = torch.randn(linear_2_out_features, linear_2_in_features) * std2,
                b2 = torch.randn(linear_2_out_features),
                W3 = torch.randn(linear_3_out_features, linear_3_in_features) * std3,
                b3 = torch.randn(linear_3_out_features),
            )
            self.grads = dict(
                dLdW1 = torch.zeros(linear_1_out_features, linear_1_in_features),
                dLdb1 = torch.zeros(linear_1_out_features),
                dLdW2 = torch.zeros(linear_2_out_features, linear_2_in_features),
                dLdb2 = torch.zeros(linear_2_out_features),
                dLdW3 = torch.zeros(linear_3_out_features, linear_3_in_features),
                dLdb3 = torch.zeros(linear_3_out_features),
            ) 

            self.activations = [activation_functions[g_function1], activation_functions[g_function2], activation_functions[g_function3]]

        # put all the cache value you need in self.cache
        self.cache = dict()


    def forward(self, x):
        """
        Args:
            x: tensor shape (batch_size, linear_1_in_features)
        """
        # TODO: Implement the forward function

        self.cache["A"] = [x] # Activation of input layer
        self.cache["Z"] = []  
        
        for i in range(self.num_layers - 1):
            # Get previous activation signal
            a_prev = self.cache["A"][-1]
            # calculate current accumulated signal
            z_cur = torch.matmul(a_prev, self.parameters[f"W{i+1}"].T) + self.parameters[f"b{i+1}"].T

            # calculate current activation signal
            activation_func, _ = self.activations[i] # Fetch the activation function from the list of activations
            a_cur = activation_func(z_cur)  # Activation step

            # store the current accumulated and activation signal
            self.cache["Z"].append(z_cur)
            self.cache["A"].append(a_cur)

        # Final output
        return self.cache["A"][-1] 
    
    def backward(self, dLdy_hat):
        """
        Args:
            dLdy_hat: The gradient tensor of shape (batch_size, linear_2_out_features)
        """
        # TODO: Implement the backward function
        
        # Start with the gradient from the output layer
        dZ = dLdy_hat  # (batch_size, output_size)
        
        for i in reversed(range(self.num_layers - 1)):
            A_curr = self.cache['A'][i]  # activation signal of current layer
            Z_curr = self.cache['Z'][i]    # accumulated signal
            
            # The error for current layer: dz = dz * g'(z_cur)
            _, activation_derivative = self.activations[i] # Fetch the activation function from the list of activations
            dZ_curr = dZ * activation_derivative(Z_curr)

            # Calculate the loss w.r.t the weight of the current layer: dldw = dz * a
            self.grads[f"dLdW{i+1}"] = 1 / len(A_curr) * torch.matmul(dZ_curr.T, A_curr)

            # Calculate the loss w.r.t the bias of the current layer
            self.grads[f"dLdb{i+1}"] = 1 / len(dZ_curr) * torch.sum(dZ_curr.T, dim=1)

            # Update the error to be used in the next iteration
            dZ = torch.matmul(dZ_curr, self.parameters[f"W{i+1}"])
        
        # Update weights and biases
        for i in range(self.num_layers - 1):
            self.parameters[f'W{i+1}'] -= self.learning_rate * self.grads[f'dLdW{i+1}']
            self.parameters[f'b{i+1}'] -= self.learning_rate * self.grads[f'dLdb{i+1}']
        
    
    def clear_grad_and_cache(self):
        for grad in self.grads:
            self.grads[grad].zero_()
        self.cache = dict()
    

def ce_loss(y, y_hat):
    """
    Args:
        y_hat: the predicted label tensor
        y: the label tensor
        
    Return:
        loss: scalar of loss
        dLdy_hat: The gradient tensor of shape (batch_size, linear_2_out_features)
    """
    # TODO: Implement the cross entropy loss

    # Calculate cross-entropy loss
    loss = -torch.mean(y * torch.log(y_hat) + (1 - y) * torch.log(1 - y_hat))

    # Calculate derivative w.r.t output
    dLdy_hat = -(y / y_hat - (1 - y) / (1 - y_hat))

    return loss, dLdy_hat

def training_validation_loss(model, x_training, y_training, x_validation, y_validation):

    # return: training and validation loss per epoch generated by globally defined training and validation instances

    num_epoch = 200
    training_loss, validation_loss = [], []

    for _ in range(num_epoch):
        model.clear_grad_and_cache()

        # Training
        y_hat = model.forward(x_training)
        L, dLdy_hat = ce_loss(y_training, y_hat)
        model.backward(dLdy_hat)
        training_loss.append(L)

        # Validation
        y_hat = model.forward(x_validation)
        L, dLdy_hat = ce_loss(y_validation, y_hat)
        validation_loss.append(L)

    return training_loss, validation_loss













