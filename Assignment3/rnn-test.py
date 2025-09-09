import numpy as np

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
        # Weight initialization
        self.Wxh = np.random.randn(hidden_size, vocab_size) * 0.01  # input to hidden
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.01  # hidden to hidden
        self.Why = np.random.randn(vocab_size, hidden_size) * 0.01  # hidden to output
        self.bh = np.zeros((hidden_size, 1))  # hidden bias
        self.by = np.zeros((vocab_size, 1))  # output bias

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
        hs[-1] = np.copy(h_prev)
        
        for t in range(len(inputs)):
            xs[t] = np.zeros((self.vocab_size, 1))  # One-hot encoding
            xs[t][inputs[t]] = 1
            
            # Hidden state computation
            hs[t] = np.tanh(np.dot(self.Wxh, xs[t]) + np.dot(self.Whh, hs[t - 1]) + self.bh)
            
            # Output layer
            ys[t] = np.dot(self.Why, hs[t]) + self.by
            ps[t] = np.exp(ys[t]) / np.sum(np.exp(ys[t]))  # Softmax
            
        return xs, hs, ps

    def backward(self, xs, hs, ps, targets, clip=5):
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

        for t in reversed(range(len(targets))):
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1  # Gradient of cross-entropy loss
            dWhy += np.dot(dy, hs[t].T)
            dby += dy

            dh = np.dot(self.Why.T, dy) + dh_next  # Backprop through Why and next dh
            dh_raw = (1 - hs[t] ** 2) * dh  # Backprop through tanh
            dbh += dh_raw
            dWxh += np.dot(dh_raw, xs[t].T)
            dWhh += np.dot(dh_raw, hs[t - 1].T)
            dh_next = np.dot(self.Whh.T, dh_raw)

            # Loss calculation
            loss += -np.log(ps[t][targets[t], 0])

        # Gradient clipping
        for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(dparam, -clip, clip, out=dparam)
        
        return loss, dWxh, dWhh, dWhy, dbh, dby

    def update_parameters(self, dWxh, dWhh, dWhy, dbh, dby, learning_rate=1e-2):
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

        # Adjusted weight shapes for concatenated input and hidden state
        concat_size = hidden_size + vocab_size
        
        self.Wf = np.random.randn(hidden_size, concat_size) * 0.01
        self.Wi = np.random.randn(hidden_size, concat_size) * 0.01
        self.Wc = np.random.randn(hidden_size, concat_size) * 0.01
        self.Wo = np.random.randn(hidden_size, concat_size) * 0.01

        # Biases for each gate
        self.bf = np.zeros((hidden_size, 1))
        self.bi = np.zeros((hidden_size, 1))
        self.bc = np.zeros((hidden_size, 1))
        self.bo = np.zeros((hidden_size, 1))

        # Output layer weights
        self.Why = np.random.randn(vocab_size, hidden_size) * 0.01
        self.by = np.zeros((vocab_size, 1))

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
        xs, hs, cs, ps, ys = {}, {}, {}, {}, {}
        hs[-1], cs[-1] = np.copy(h_prev), np.copy(c_prev)

        for t in range(len(inputs)):
            xs[t] = np.zeros((self.vocab_size, 1))
            xs[t][inputs[t]] = 1

            # Concatenate h_prev and x_t
            concat = np.vstack((hs[t - 1], xs[t]))

            # LSTM gates
            ft = self.sigmoid(np.dot(self.Wf, concat) + self.bf)  # Forget gate
            it = self.sigmoid(np.dot(self.Wi, concat) + self.bi)  # Input gate
            c_hat = np.tanh(np.dot(self.Wc, concat) + self.bc)     # Candidate cell state
            ct = ft * cs[t - 1] + it * c_hat                       # Cell state
            ot = self.sigmoid(np.dot(self.Wo, concat) + self.bo)   # Output gate
            ht = ot * np.tanh(ct)                                  # Hidden state

            # Output layer
            ys[t] = np.dot(self.Why, ht) + self.by
            ps[t] = np.exp(ys[t] - np.max(ys[t])) / np.sum(np.exp(ys[t] - np.max(ys[t])))  # Softmax

            hs[t], cs[t] = ht, ct  # Save hidden and cell states

        return xs, hs, cs, ps

    def backward(self, xs, hs, cs, ps, targets, clip=1):

        # Initialize gradients with the same shapes as the weight matrices
        dWf, dWi, dWc, dWo = np.zeros_like(self.Wf), np.zeros_like(self.Wi), np.zeros_like(self.Wc), np.zeros_like(self.Wo)
        dbf, dbi, dbc, dbo = np.zeros_like(self.bf), np.zeros_like(self.bi), np.zeros_like(self.bc), np.zeros_like(self.bo)
        dWhy, dby = np.zeros_like(self.Why), np.zeros_like(self.by)
        
        dh_next = np.zeros((self.hidden_size, 1))
        dc_next = np.zeros((self.hidden_size, 1))
        
        loss = 0

        for t in reversed(range(len(targets))):
            # Calculate loss and gradient for output layer
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1
            dWhy += np.dot(dy, hs[t].T)
            dby += dy

            # Backprop into hidden state and output gate
            # print("shape", self.Why.T.shape, dy.shape, dh_next.shape)
            dh = np.dot(self.Why.T, dy) + dh_next
            
            # Concatenate hidden state and input vector to calculate all gate updates
            concat_hx = np.vstack((hs[t - 1], xs[t]))

            # Output gate gradients
            do = dh * np.tanh(cs[t])
            do_raw = do * self.sigmoid_derivative(np.dot(self.Wo, concat_hx) + self.bo)
            dWo += np.dot(do_raw, concat_hx.T)
            dbo += do_raw

            # Cell state gradient
            dc = dh * self.sigmoid(np.dot(self.Wo, concat_hx) + self.bo) * self.tanh_derivative(np.tanh(cs[t])) + dc_next
            dc_hat = dc * self.sigmoid(np.dot(self.Wi, concat_hx) + self.bi)
            dWc += np.dot(dc_hat, concat_hx.T)
            dbc += dc_hat

            # Input gate gradient
            di = dc * np.tanh(np.dot(self.Wc, concat_hx) + self.bc)
            di_raw = di * self.sigmoid_derivative(np.dot(self.Wi, concat_hx) + self.bi)
            dWi += np.dot(di_raw, concat_hx.T)
            dbi += di_raw

            # Forget gate gradient
            df = dc * cs[t - 1]
            df_raw = df * self.sigmoid_derivative(np.dot(self.Wf, concat_hx) + self.bf)
            dWf += np.dot(df_raw, concat_hx.T)
            dbf += df_raw

            # Update next hidden and cell states
            # print("next shape: ", np.dot(self.Wf.T, df_raw).shape, np.dot(self.Wf.T[:, :self.hidden_size], df_raw).shape)
            # dh_next = np.dot(self.Wf.T, df_raw) + np.dot(self.Wi.T, di_raw) + np.dot(self.Wc.T, dc_hat) + np.dot(self.Wo.T, do_raw)
            dh_next = (np.dot(self.Wf.T[:, :self.hidden_size], df_raw) + 
                        np.dot(self.Wi.T[:, :self.hidden_size], di_raw) + 
                        np.dot(self.Wc.T[:, :self.hidden_size], dc_hat) + 
                        np.dot(self.Wo.T[:, :self.hidden_size], do_raw))[:self.hidden_size, :]
            dc_next = dc * self.sigmoid(np.dot(self.Wf, concat_hx) + self.bf)

            # Accumulate loss
            loss += -np.log(ps[t][targets[t], 0] + 1e-8)

        # Clip gradients to avoid exploding gradients
        for dparam in [dWf, dWi, dWc, dWo, dbf, dbi, dbc, dbo, dWhy, dby]:
            np.clip(dparam, -clip, clip, out=dparam)

        return loss, dWf, dWi, dWc, dWo, dbf, dbi, dbc, dbo, dWhy, dby


    def update_parameters(self, dWf, dWi, dWc, dWo, dbf, dbi, dbc, dbo, dWhy, dby, learning_rate=1e-2):
        # Update parameters with gradients
        self.Wf -= learning_rate * dWf
        self.Wi -= learning_rate * dWi
        self.Wc -= learning_rate * dWc
        self.Wo -= learning_rate * dWo
        self.bf -= learning_rate * dbf
        self.bi -= learning_rate * dbi
        self.bc -= learning_rate * dbc
        self.bo -= learning_rate * dbo
        self.Why -= learning_rate * dWhy
        self.by -= learning_rate * dby

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def sigmoid_derivative(x):
        return x * (1 - x)

    @staticmethod
    def tanh_derivative(x):
        return 1 - x ** 2

# Train function
# def train(model, data, char_to_idx, idx_to_char, seq_length, learning_rate, epochs=10):
#     vocab_size = len(char_to_idx)
#     h_prev = np.zeros((model.hidden_size, 1))  # Initial hidden state

#     for epoch in range(epochs):
#         # Initialize loss
#         total_loss = 0
#         p = 0  # Position in the data

#         while p + seq_length + 1 < len(data):
#             # Prepare inputs and targets as indices
#             inputs = [char_to_idx[ch] for ch in data[p:p + seq_length]]
#             targets = [char_to_idx[ch] for ch in data[p + 1:p + seq_length + 1]]
            
#             # Forward and backward passes
#             xs, hs, ps = model.forward(inputs, h_prev)
#             loss, dWxh, dWhh, dWhy, dbh, dby = model.backward(xs, hs, ps, targets)
#             model.update_parameters(dWxh, dWhh, dWhy, dbh, dby, learning_rate)

#             # Update total loss and move pointer
#             total_loss += loss
#             h_prev = hs[len(inputs) - 1]  # Carry the last hidden state
#             p += seq_length

#         # Print epoch loss
#         avg_loss = total_loss / (len(data) // seq_length)
#         print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {avg_loss:.4f}")

def train(model, data, char_to_idx, idx_to_char, seq_length, learning_rate, epochs=20):
    """
    Train an RNN model (VanillaRNN or LSTM) on text data.

    Parameters:
        model (VanillaRNN or LSTM): The RNN model to be trained.
        data (str): The entire training text data.
        char_to_idx (dict): Dictionary mapping characters to unique indices.
        idx_to_char (dict): Dictionary mapping indices to characters.
        seq_length (int): Number of characters per training sequence.
        learning_rate (float): Learning rate for updating the model's parameters.
        epochs (int, optional): Number of training epochs. Defaults to 50.
    """
    n, p = len(data), 0
    hidden_size = model.hidden_size
    smooth_loss = -np.log(1.0 / len(char_to_idx)) * seq_length  # Initial loss

    for epoch in range(epochs):
        # Reset hidden and cell states for each epoch
        if isinstance(model, LSTM):
            h_prev = np.zeros((hidden_size, 1))
            c_prev = np.zeros((hidden_size, 1))
        else:
            h_prev = np.zeros((hidden_size, 1))

        for i in range(0, n - seq_length, seq_length):
            inputs = [char_to_idx[ch] for ch in data[i:i + seq_length]]
            targets = [char_to_idx[ch] for ch in data[i + 1:i + seq_length + 1]]

            # Forward pass
            if isinstance(model, LSTM):
                xs, hs, cs, ps = model.forward(inputs, h_prev, c_prev)
                h_prev, c_prev = hs[len(inputs) - 1], cs[len(inputs) - 1]
            else:
                xs, hs, ps = model.forward(inputs, h_prev)
                h_prev = hs[len(inputs) - 1]

            # Loss calculation
            loss, dWxh, dWhh, dWhy, dbh, dby = 0, 0, 0, 0, 0, 0
            if isinstance(model, LSTM):
                loss, dWf, dWi, dWc, dWo, dbf, dbi, dbc, dbo, dWhy, dby = model.backward(xs, hs, cs, ps, targets)
                model.update_parameters(dWf, dWi, dWc, dWo, dbf, dbi, dbc, dbo, dWhy, dby, learning_rate)
            else:
                loss, dWxh, dWhh, dWhy, dbh, dby = model.backward(xs, hs, ps, targets)
                model.update_parameters(dWxh, dWhh, dWhy, dbh, dby, learning_rate)

            smooth_loss = smooth_loss * 0.999 + loss * 0.001

        # Print progress
        print(f'Epoch {epoch + 1}/{epochs}, Loss: {smooth_loss:.4f}')



# Generate function
def generate_RNN(model, seed_idx, length, idx_to_char):
    """
    Generates text by sampling from the model's predictions for RNN.

    Args:
        model (VanillaRNN or LSTM): The trained RNN model (either Vanilla RNN or LSTM).
        seed_idx (int): The index of the seed character to start text generation.
        length (int): Number of characters to generate.
        idx_to_char (dict): Dictionary mapping indices to characters.

    Returns:
        str: Generated text sequence as a string.
    """
    h = np.zeros((model.hidden_size, 1))  # Initialize hidden state
    x = np.zeros((model.vocab_size, 1))   # One-hot encoding for the seed character
    x[seed_idx] = 1
    result = []

    for _ in range(length):
        h = np.tanh(np.dot(model.Wxh, x) + np.dot(model.Whh, h) + model.bh)
        y = np.dot(model.Why, h) + model.by
        p = np.exp(y) / np.sum(np.exp(y))  # Softmax for probabilities

        # Sample from the distribution
        idx = np.random.choice(range(model.vocab_size), p=p.ravel())
        x = np.zeros((model.vocab_size, 1))
        x[idx] = 1  # Update x to the chosen character
        result.append(idx_to_char[idx])

    return ''.join(result)

def generate_LSTM(model, seed_idx, length, idx_to_char):
    """
    Generates text by sampling from the model's predictions for LSTM.

    Args:
        model (VanillaRNN or LSTM): The trained RNN model (either Vanilla RNN or LSTM).
        seed_idx (int): The index of the seed character to start text generation.
        length (int): Number of characters to generate.
        idx_to_char (dict): Dictionary mapping indices to characters.

    Returns:
        str: Generated text sequence as a string.
    """
    # Initialize the input vector (one-hot encoding of the seed character index)
    x = np.zeros((model.vocab_size, 1))
    x[seed_idx] = 1

    # Initialize the hidden and cell states
    h = np.zeros((model.hidden_size, 1))
    c = np.zeros((model.hidden_size, 1))

    # Store generated characters
    generated_text = []

    for t in range(length):
        # Forward pass for one character
        concat_hx = np.vstack((h, x))

        # Calculate gates and next cell and hidden states
        f_gate = model.sigmoid(np.dot(model.Wf, concat_hx) + model.bf)
        i_gate = model.sigmoid(np.dot(model.Wi, concat_hx) + model.bi)
        c_hat = np.tanh(np.dot(model.Wc, concat_hx) + model.bc)
        o_gate = model.sigmoid(np.dot(model.Wo, concat_hx) + model.bo)

        # Update cell state and hidden state
        c = f_gate * c + i_gate * c_hat
        h = o_gate * np.tanh(c)

        # Output layer to get the probability distribution over characters
        y = np.dot(model.Why, h) + model.by
        p = np.exp(y) / np.sum(np.exp(y))

        # Sample a character index based on the probabilities
        idx = np.random.choice(range(model.vocab_size), p=p.ravel())
        generated_text.append(idx_to_char[idx])

        # Update the input for the next iteration
        x = np.zeros((model.vocab_size, 1))
        x[idx] = 1  # set the next input as the sampled character

    # Return the generated text
    return ''.join(generated_text)



# Example usage
hidden_size = 50
seq_length = 25
learning_rate = 1e-4
text, char_to_idx, idx_to_char, vocab_size = load_data("./500.txt")
print(vocab_size)
print("training start")
# model = VanillaRNN(vocab_size, hidden_size)  # or 
model = LSTM(vocab_size, hidden_size)
train(model, text, char_to_idx, idx_to_char, seq_length, learning_rate)
print("training done")
print(generate_LSTM(model, seed_idx=char_to_idx['a'], length=20, idx_to_char=idx_to_char))