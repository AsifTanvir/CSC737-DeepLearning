import numpy as np
import matplotlib.pyplot as plt

# Function to generate linear regression dataset
def generate_dataset_linear_regression(dataset_size, feature_size, weights=[3, -1, 2.5, 1], noise_std=1.0 ):

    # For generating uniform random data for x
    X = np.random.rand(dataset_size, feature_size)
    
    # Applying the linear transformation to generate y
    y = np.dot(X, weights)
    
    # Added Gaussian noise with mean 0 and standard deviation 1 to y
    noise = np.random.normal(0, noise_std, dataset_size)
    y += noise
    
    return X,y

# Function to generate Gaussian data for a class
def generate_gaussian_data(dataset_size, mean, cov, label):
    
    X = np.random.multivariate_normal(mean, cov, dataset_size)
    y = np.full(dataset_size, label)
    return X, y

#Function to generate Logistic Regression Dataset
def generate_dataset_logistic_regression(dataset_size, feature_size):
    mean_class_0 = [1, 1, 1, 1]
    mean_class_1 = [-1, -1, -1, -1]

    # Identity matrix as the covariance
    cov_identity = np.eye(feature_size)

    # Generate training data for y = 0 and y = 1
    X_class_0, y_class_0 = generate_gaussian_data(dataset_size, mean_class_0, cov_identity, 0)
    X_class_1, y_class_1 = generate_gaussian_data(dataset_size, mean_class_1, cov_identity, 1)

    # Combine class 0 and class 1 training data
    X = np.vstack((X_class_0, X_class_1))
    y = np.concatenate((y_class_0, y_class_1))

    return X,y

# Loss function
def calculate_loss(X,y,m, weights, is_logistic):
    
    #  compute the loss (for monitoring)
    if is_logistic:
        # Sigmoid function as activation function -> y = 1 / (1 + e^-z)
        y_pred_full = 1 / (1 + np.exp(-np.dot(X, weights))) 
        loss = -(1 / m) * np.sum(y * np.log(y_pred_full) + (1 - y) * np.log(1 - y_pred_full)) # Logistic regression loss (cross-entropy)
    else:
        # Linear regression loss (mean squared error)
        y_pred_full = np.dot(X, weights)
        loss = (1 / m) * np.sum((y_pred_full - y) ** 2)
    
    return loss

# Batch, Mini-batch and Stochastic Gradient Descent implementation
def gradient_descent(X, y, weights, learning_rate, n_iterations, batch_size, is_logistic):
    m, _ = X.shape
    loss_history = []
    
    for i in range(n_iterations):
        # Shuffling the data at the start of each iteration
        indices = np.random.permutation(m)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        # Split into batches
        for start in range(0, m, batch_size):
            ## If batch size = 1, then the variable end will increment only 1 and the gradient will be calculated for each sample ---> It will be stochastic gradient descent
            ## If batch size = sample size, then the end variable will be the last index and it will iterate through all of the samples ---> This is batch gradient descenet
            ## For any other batch size ---> it is mini batch algorithm
            end = start + batch_size 
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            
            # Predict the target values
            if is_logistic:
                # Logistic regression hypothesis
                y_pred_batch = 1 / (1 + np.exp(-np.dot(X_batch, weights)))
            else:
                # Linear regression hypothesis
                y_pred_batch = np.dot(X_batch, weights)
            
            # Compute the gradient using this formula (2/m * (X.T*(Y_pred - Y)))
            current_batch_size = len(y_batch)  # Batch size m 
            gradient = (2 / current_batch_size) * np.dot(X_batch.T, (y_pred_batch - y_batch))  # Gradient of the cost function
            
            # Update the weights
            weights = weights - learning_rate * gradient
        
        loss = calculate_loss(X,y,m, weights, is_logistic)
        
        loss_history.append(loss)
        
    
    return loss_history

# Plotting the loss vs iterations
def plot_loss(train_loss_history, test_loss_history, n_iterations, title):
    iterations = np.arange(n_iterations)
    plt.plot(iterations, train_loss_history, label='Train Loss')
    plt.plot(iterations, test_loss_history, label='Test Loss')
    plt.title(title)
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()

def generating_reports(batch_size, learning_rate, weight, feature_size, graph_label):
    # Number of samples
    n_samples_train_linear = 8192
    n_samples_test_linear = 8192
    n_samples_train_logistic = 4096
    n_samples_test_logistic = 8192

    train_data_linear_X, train_data_linear_y = generate_dataset_linear_regression(n_samples_train_linear, feature_size)
    test_data_linear_X, test_data_linear_y = generate_dataset_linear_regression(n_samples_test_linear, feature_size)

    train_data_logistic_X, train_data_logistic_y = generate_dataset_logistic_regression(n_samples_train_logistic, feature_size)
    test_data_logistic_X, test_data_logistic_y = generate_dataset_logistic_regression(n_samples_test_logistic, feature_size)


    n_iterations = np.random.random_integers(100, 200, size = 2) # Creating 2 random iteration numbers between 100 and 200

    for n_iteration in n_iterations:
        loss_train_linear = gradient_descent(train_data_linear_X, train_data_linear_y, weight, learning_rate, n_iteration, batch_size, False)
        loss_test_linear = gradient_descent(test_data_linear_X, test_data_linear_y, weight, learning_rate, n_iteration, batch_size, False)
        
        plot_loss(loss_train_linear, loss_test_linear, n_iteration, f'{graph_label} in linear regression')
        

        loss_train_logistic = gradient_descent(train_data_logistic_X, train_data_logistic_y, weight, learning_rate, n_iteration, batch_size, True)
        loss_test_logistic = gradient_descent(test_data_logistic_X, test_data_logistic_y, weight, learning_rate, n_iteration, batch_size, True)
        
        plot_loss(loss_train_logistic, loss_test_logistic, n_iteration, f'{graph_label} in logistic regression')


init_batch_size = 32
init_learning_rate = 0.1
feature_size = 4
zero_weight = np.zeros(feature_size)
uniform_weight = np.random.uniform(0, 1, size=feature_size)

#Generate reports for 2 different weights
generating_reports(init_batch_size, init_learning_rate, zero_weight, feature_size, 'Loss for zero weights')
generating_reports(init_batch_size, init_learning_rate, uniform_weight, feature_size, 'Loss for uniform weights')

#Generate reports for different batch sizes
batch_sizes = [2, 32, 256, 512]
for b_s in batch_sizes:
    generating_reports(b_s, init_learning_rate, zero_weight, feature_size, f'Loss for batch size {b_s}')

#Generate reports for different learning rate
learning_rates = [0.05, 0.1, 0.2, 0.3]
for l_r in learning_rates:
    generating_reports(init_batch_size, l_r, zero_weight, feature_size, f'Loss for learning rate {l_r}')