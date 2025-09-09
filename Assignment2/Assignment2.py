import numpy as np

# Activation functions and their derivatives
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Loss function: Binary Cross-Entropy for multi-label classification
def binary_cross_entropy(y_true, y_pred):
    return -np.mean(y_true * np.log(y_pred + 1e-8) + (1 - y_true) * np.log(1 - y_pred + 1e-8))

# Derivative of binary cross-entropy loss with respect to predictions
def binary_cross_entropy_derivative(y_true, y_pred):
    return -(y_true / (y_pred + 1e-8)) + (1 - y_true) / (1 - y_pred + 1e-8)

# Neural network class
class NeuralNetwork:
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size, learning_rate=0.01):
        # Initialize weights randomly for each layer
        self.W1 = np.random.randn(input_size, hidden_size1)
        self.b1 = np.zeros((1, hidden_size1))
        
        self.W2 = np.random.randn(hidden_size1, hidden_size2)
        self.b2 = np.zeros((1, hidden_size2))
        
        self.W3 = np.random.randn(hidden_size2, output_size)
        self.b3 = np.zeros((1, output_size))
        
        self.learning_rate = learning_rate

    # Forward pass
    def forward(self, X):
        # Layer 1
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = sigmoid(self.Z1)

        # Layer 2
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = sigmoid(self.Z2)

        # Output layer
        self.Z3 = np.dot(self.A2, self.W3) + self.b3
        self.A3 = sigmoid(self.Z3)

        return self.A3
    
    # Backward pass
    def backward(self, X, y):
        # Output layer error
        m = y.shape[0]
        dA3 = binary_cross_entropy_derivative(y, self.A3)  # Derivative of loss wrt output
        dZ3 = dA3 * sigmoid_derivative(self.A3)            # Derivative wrt Z3
        dW3 = np.dot(self.A2.T, dZ3) / m                   # Gradient wrt W3
        db3 = np.sum(dZ3, axis=0, keepdims=True) / m       # Gradient wrt b3

        # Layer 2 error
        dA2 = np.dot(dZ3, self.W3.T)
        dZ2 = dA2 * sigmoid_derivative(self.A2)
        dW2 = np.dot(self.A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        # Layer 1 error
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * sigmoid_derivative(self.A1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        # Update weights and biases
        self.W3 -= self.learning_rate * dW3
        self.b3 -= self.learning_rate * db3
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1

    # Training the neural network
    def train(self, X, y, epochs):
        for epoch in range(epochs):
            # Forward pass
            y_pred = self.forward(X)

            # Compute loss
            loss = binary_cross_entropy(y, y_pred)

            # Backward pass
            self.backward(X, y)

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss}")

# Example usage
if __name__ == "__main__":
    # Sample data
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # Input (2 features)
    y = np.array([[0, 1], [1, 0], [1, 0], [0, 1]])  # Multi-label output (2 labels)

    # Define the neural network
    nn = NeuralNetwork(input_size=2, hidden_size1=3, hidden_size2=2, output_size=2, learning_rate=0.1)

    # Train the network
    nn.train(X, y, epochs=1000)

    # Predictions
    predictions = nn.forward(X)
    print("Predictions:")
    print(predictions)
