import numpy as np
from collections import Counter

# Data Preparation
def load_data(file_path):
    """
    Loads and processes the text file, preparing data for the RNN model.

    Args:
        file_path (str): Path to the text file

    Returns:
        text (str): The entire text in lowercase.
        char_to_idx (dict): A dictionary mapping each character to a unique index.
        idx_to_char (dict): A dictionary mapping each index to its corresponding character.
        vocab_size (int): The number of unique characters in the text (vocabulary size).
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read().lower()
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    return text, char_to_idx, idx_to_char, vocab_size

# Hyperparameters (change these based on the experiments)
#hidden_size = 100
#seq_length = 50
#learning_rate = 1e-2

# Vanilla RNN
class VanillaRNN:
    def __init__(self, vocab_size, hidden_size):
        """
        Initializes the Vanilla RNN model with random weights and zero biases.

        Args:
            vocab_size (int): The size of the vocabulary (unique characters).
            hidden_size (int): The number of units in the hidden layer.
        """
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.Wxh = np.random.randn(hidden_size, vocab_size) * 0.01
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.Why = np.random.randn(vocab_size, hidden_size) * 0.01
        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((vocab_size, 1))

    def forward(self, inputs, h_prev):
        """
        Forward pass through the Vanilla RNN.

        Args:
            inputs (list of int): List of indices representing the input characters.
            h_prev (np.ndarray): The previous hidden state, of shape (hidden_size, 1).

        Returns:
            xs (dict): Dictionary of one-hot encoded input vectors.
            hs (dict): Dictionary of hidden states for each timestep.
            ps (dict): Dictionary of softmax probabilities for each timestep.
        """
        xs, hs, ys, ps = {}, {}, {}, {}
        # xs, hs, ps = {}, {}, {}
        hs[-1] = np.copy(h_prev)  # Initial hidden state
        
        # Forward pass through the sequence
        for t in range(len(inputs)):
            xs[t] = inputs[t]  # Store the one-hot encoded input at timestep t
            hs[t] = np.tanh(np.dot(self.Wxh, xs[t]) + np.dot(self.Whh, hs[t-1]) + self.bh)  # Compute hidden state
            ys = np.dot(self.Why, hs[t]) + self.by  # Compute output
            ps[t] = np.exp(ys) / np.sum(np.exp(ys))  # Softmax probabilities for each timestep
        
        return xs, hs, ps

    def backward(self, xs, hs, ps, targets, clipping_threshold=5):
        """
        Backward pass for calculating gradients for weights and biases.

        Args:
            xs (dict): Dictionary of one-hot encoded input vectors.
            hs (dict): Dictionary of hidden states for each timestep.
            ps (dict): Dictionary of softmax probabilities for each timestep.
            targets (list of int): List of target character indices for each timestep.

        Returns:
            loss (float): The cross-entropy loss for the sequence.
            dWxh (np.ndarray): Gradient of the input-to-hidden weights.
            dWhh (np.ndarray): Gradient of the hidden-to-hidden weights.
            dWhy (np.ndarray): Gradient of the hidden-to-output weights.
            dbh (np.ndarray): Gradient of the hidden layer biases.
            dby (np.ndarray): Gradient of the output layer biases.
        """
        dWxh, dWhh, dWhy = np.zeros_like(self.Wxh), np.zeros_like(self.Whh), np.zeros_like(self.Why)
        dbh, dby = np.zeros_like(self.bh), np.zeros_like(self.by)
        dh_next = np.zeros_like(hs[0])
        loss = 0

        # Backward pass through the sequence
        for t in reversed(range(len(xs))):
            dy = np.copy(ps[t])  # Gradient of output probabilities
            dy[targets[t]] -= 1  # Apply cross-entropy loss gradient
            dWhy += np.dot(dy, hs[t].T)  # Gradients for Why
            dby += dy  # Gradients for by
            
            # Backpropagate into hidden state
            dh = np.dot(self.Why.T, dy) + dh_next  # Accumulate the gradient from the next timestep
            dh_raw = (1 - hs[t] ** 2) * dh  # Derivative of tanh for current timestep
            
            dbh += dh_raw  # Gradients for bh
            dWxh += np.dot(dh_raw, xs[t].T)  # Gradients for Wxh
            dWhh += np.dot(dh_raw, hs[t-1].T)  # Gradients for Whh
            
            dh_next = np.dot(self.Whh.T, dh_raw)  # Propagate gradient to previous timestep
            
        # Clip gradients to avoid exploding gradients
        for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(dparam, -clipping_threshold, clipping_threshold, out=dparam)

        return loss, dWxh, dWhh, dWhy, dbh, dby

    def update_parameters(self, dWxh, dWhh, dWhy, dbh, dby, learning_rate):
        """
        Updates weights and biases using the calculated gradients.

        Args:
            dWxh (np.ndarray): Gradient of the input-to-hidden weights.
            dWhh (np.ndarray): Gradient of the hidden-to-hidden weights.
            dWhy (np.ndarray): Gradient of the hidden-to-output weights.
            dbh (np.ndarray): Gradient of the hidden layer biases.
            dby (np.ndarray): Gradient of the output layer biases.
            learning_rate (float): Learning rate for parameter updates.
        """
        self.Wxh -= learning_rate * dWxh
        self.Whh -= learning_rate * dWhh
        self.Why -= learning_rate * dWhy
        self.bh -= learning_rate * dbh
        self.by -= learning_rate * dby

# LSTM
class LSTM:
    def __init__(self, vocab_size, hidden_size):
        """
        Initializes the LSTM model with random weights and zero biases.

        Args:
            vocab_size (int): The size of the vocabulary (unique characters).
            hidden_size (int): The number of units in the hidden layer.
        """
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.Wf = np.random.randn(hidden_size, vocab_size + hidden_size) * 0.01
        self.Wi = np.random.randn(hidden_size, vocab_size + hidden_size) * 0.01
        self.Wo = np.random.randn(hidden_size, vocab_size + hidden_size) * 0.01
        self.Wc = np.random.randn(hidden_size, vocab_size + hidden_size) * 0.01
        self.Wy = np.random.randn(vocab_size, hidden_size) * 0.01
        self.bf, self.bi, self.bo, self.bc, self.by = [np.zeros((hidden_size, 1)) for _ in range(5)]

    def forward(self, inputs, h_prev, c_prev):
        """
        Forward pass through the LSTM.

        Args:
            inputs (list of int): List of indices representing the input characters.
            h_prev (np.ndarray): The previous hidden state, of shape (hidden_size, 1).
            c_prev (np.ndarray): The previous cell state, of shape (hidden_size, 1).

        Returns:
           xs (dict): Dictionary of one-hot encoded input vectors.
           hs (dict): Dictionary of hidden states for each timestep.
           cs (dict): Dictionary of cell states for each timestep.
           ps (dict): Dictionary of softmax probabilities for each timestep.
        """
        xs, hs, cs, ps = {}, {}, {}, {}
        pass
        return xs, hs, cs, ps

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    # Implement backward and update functions similar to Vanilla RNN

# Training and Text Generation functions are similar

# Training Loop
def train(model, data, char_to_idx, idx_to_char, seq_length, learning_rate, epochs=10):
    """
    Trains the RNN model using backpropagation through time for a given number of epochs.

    Args:
        model (VanillaRNN or LSTM): The RNN model to be trained (either Vanilla RNN or LSTM).
        data (str): The entire training text data.
        char_to_idx (dict): Dictionary mapping characters to unique indices.
        idx_to_char (dict): Dictionary mapping indices to their respective characters.
        seq_length (int): Number of characters per training sequence.
        learning_rate (float): Learning rate for updating the model's parameters.
        epochs (int, optional): Number of training epochs. Defaults to 50.

    Returns:
        None: This function trains the model in place without returning any values.
    """
    # Convert text data to indices
    data_size = len(data)
    vocab_size = len(char_to_idx)
    h_prev = np.zeros((model.hidden_size, 1))  # Initial hidden state
    
    for epoch in range(epochs):
        # Initialize loss for the epoch
        epoch_loss = 0
        p = 0  # Start of the sequence in the data

        # Process data in sequences of seq_length
        while p + seq_length + 1 < data_size:
            # Prepare inputs and targets for the sequence
            inputs = [np.eye(vocab_size)[:, char_to_idx[ch]].reshape(-1, 1) for ch in data[p:p + seq_length]]
            targets = [char_to_idx[ch] for ch in data[p + 1:p + seq_length + 1]]
            
            # Forward and backward pass
            xs, hs, ps = model.forward(inputs, h_prev)
            loss = 0
            for t in range(len(targets)):
                loss -= np.log(ps[t][targets[t], 0])  # Calculate loss (cross-entropy)
            epoch_loss += loss
            
            # Backward pass and parameter update
            _, dWxh, dWhh, dWhy, dbh, dby = model.backward(xs, hs, ps, targets)
            model.update_parameters(dWxh, dWhh, dWhy, dbh, dby, learning_rate)
            
            # Update the hidden state to continue sequence training
            h_prev = hs[len(inputs) - 1]

            # Move to the next sequence chunk
            p += seq_length
        
        # Print loss for the epoch
        avg_loss = epoch_loss / (data_size // seq_length)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

# Text Generation
def generate_text(model, seed_idx, length, idx_to_char):
    """
    Generates text by sampling from the model's predictions.

    Args:
        model (VanillaRNN or LSTM): The trained RNN model (either Vanilla RNN or LSTM).
        seed_idx (int): The index of the seed character to start text generation.
        length (int): Number of characters to generate.
        idx_to_char (dict): Dictionary mapping indices to characters.

    Returns:
        str: Generated text sequence as a string.
    """
    # Initialize input vector for the seed character and hidden state
    vocab_size = len(idx_to_char)
    x = np.zeros((vocab_size, 1))
    x[seed_idx] = 1
    h = np.zeros((model.hidden_size, 1))  # Initial hidden state
    
    # Initialize generated text with the seed character
    generated_text = idx_to_char[seed_idx]
    
    for _ in range(length - 1):
        # Forward pass for the current input character
        xs, hs, ps = model.forward([x], h)
        
        # Sample a character from the probability distribution
        p = ps[0].ravel()
        idx = np.random.choice(range(vocab_size), p=p)
        char = idx_to_char[idx]
        
        # Append the generated character to the output
        generated_text += char
        
        # Update input and hidden state for the next character
        x = np.zeros((vocab_size, 1))
        x[idx] = 1
        h = hs[0]
    
    return generated_text

# Example usage
hidden_size = 50
seq_length = 25
learning_rate = 1e-3
text, char_to_idx, idx_to_char, vocab_size = load_data("./500.txt")
print(vocab_size)
print("training start")
model = VanillaRNN(vocab_size, 25)  # or model = LSTM(vocab_size, hidden_size)
train(model, text, char_to_idx, idx_to_char, seq_length, learning_rate)
print("training done")
print(generate_text(model, seed_idx=char_to_idx['a'], length=200, idx_to_char=idx_to_char))

##############################################################################################
#  Qualitative Evaluation
##############################################################################################

def character_ngram_coherence(text, n=3):
    """
    Calculates the coherence of character n-grams within a text by measuring the ratio of unique n-grams
    to the total number of n-grams. A higher ratio indicates more diversity in n-gram usage.

    Args:
        text (str): The text from which to calculate n-gram coherence.
        n (int, optional): The length of the n-grams. Defaults to 3.

    Returns:
        float: The ratio of unique n-grams to total n-grams. A higher value generally indicates better coherence.
    """
    # Extract all n-grams of length `n` from `text`
    ngrams = [text[i:i+n] for i in range(len(text) - n + 1)]
    
    # Count the frequency of each n-gram
    ngram_counts = Counter(ngrams)
    
    # Calculate the total number of n-grams and the ratio of unique n-grams
    total_ngrams = sum(ngram_counts.values())
    unique_ratio = len(ngram_counts) / total_ngrams
    
    return unique_ratio


def longest_common_subsequence(seq1, seq2):
    """
    Computes the normalized length of the Longest Common Subsequence (LCS) between two character sequences,
    providing a similarity measure between 0 and 1. Higher values indicate more similarity.

    Args:
        seq1 (str): The first character sequence.
        seq2 (str): The second character sequence.

    Returns:
        float: The normalized LCS length, representing the similarity between the two sequences.
    """
    # Initialize the lengths of the sequences
    m, n = len(seq1), len(seq2)
    
    # Create a 2D array to store the lengths of LCS up to each point
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    # Compute the LCS length using dynamic programming
    for i in range(m):
        for j in range(n):
            if seq1[i] == seq2[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i + 1][j], dp[i][j + 1])
    
    # Normalize LCS length by the length of the shorter sequence
    return dp[m][n] / min(len(seq1), len(seq2))


# Example Usage:
# Generate text after training
#generated_text = generate_text(model, seed_idx=char_to_idx['a'], length=200, idx_to_char=idx_to_char)

# Example of text coherence evaluation
#ngram_coherence_score = character_ngram_coherence(generated_text, n=3)
#print(f"Character 3-gram coherence score: {ngram_coherence_score:.4f}")

# Example of sequence similarity evaluation using LCS
# Assuming 'text' is the original training data used to generate 'generated_text'
#similarity_score = longest_common_subsequence(generated_text, text[:200])
#print(f"Longest Common Subsequence similarity score: {similarity_score:.4f}")

# text, char_to_idx, idx_to_char, vocab_size = load_data("./gutenberg_data.txt")
# print(vocab_size)