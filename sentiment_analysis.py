import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional
import numpy as np

# --- 1. Load and Pre-process Data ---

# Parameters
vocab_size = 10000  # Size of vocabulary (top 10k most frequent words)
max_length = 250    # Max length of a review

# Load the IMDB dataset (it's already pre-tokenized)
print("Loading data...")
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

# Pad sequences to ensure all reviews have the same length
print("Padding sequences...")
X_train_padded = pad_sequences(X_train, maxlen=max_length, padding='post', truncating='post')
X_test_padded = pad_sequences(X_test, maxlen=max_length, padding='post', truncating='post')

# --- 2. Build the Deep Learning Model ---

# Define the model architecture
print("Building the LSTM model...")
embedding_dim = 16

model = Sequential([
    # Embedding layer: Converts integer indices into dense vectors
    # Input_dim is our vocabulary size, output_dim is the vector size for each word
    Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length),
    
    # LSTM layer: Processes the sequence of vectors
    # Using Bidirectional to learn from sequence in both directions
    Bidirectional(LSTM(64)),
    
    # Dense hidden layer
    Dense(64, activation='relu'),
    
    # Output layer: Single neuron with sigmoid activation
    # for binary classification (positive/negative)
    Dense(1, activation='sigmoid')
])

# --- 3. Compile the Model ---

print("Compiling model...")
model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# Print a summary of the model (TAKE SCREENSHOT 1 HERE)
print("\n--- Model Summary ---")
model.summary()
print("---------------------\n")


# --- 4. Train the Model ---

print("Training model... (This may take a few minutes)")
# We will train for 5 epochs. A validation split helps check for overfitting.
# (TAKE SCREENSHOT 2 DURING THIS PROCESS)
history = model.fit(
    X_train_padded,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2  # Use 20% of training data for validation
)

# --- 5. Evaluate the Model ---

print("\nEvaluating model on test data...")
# (TAKE SCREENSHOT 3 OF THIS OUTPUT)
results = model.evaluate(X_test_padded, y_test, verbose=2)
print(f"\nTest Loss: {results[0]:.4f}, Test Accuracy: {results[1]:.4f}")


# --- 6. Create Inference Function for New Reviews ---

# We need the word_index to convert our own text to sequences
word_index = imdb.get_word_index()

# We must add 3 special tokens: <PAD>, <START>, <UNK> (unknown)
word_index = {k:(v+3) for k,v in word_index.items()}
word_index["<PAD>"] = 0
word_index["<START>"] = 1
word_index["<UNK>"] = 2

# We also need a reverse map to decode reviews (optional, but good)
reverse_word_index = {v: k for k, v in word_index.items()}

def preprocess_text(text):
    """Converts a raw text string into a padded sequence of integers."""
    # Convert to lowercase and remove punctuation (simple)
    text = text.lower().replace('[^\w\s]',' ')
    words = text.split()
    
    # Convert words to integer indices
    # Use word_index.get(word, 2) to default to <UNK> if word is not found
    sequence = [word_index.get(word, 2) for word in words]
    sequence = [1] + sequence # Add <START> token
    
    # Pad the sequence
    padded_sequence = pad_sequences([sequence], maxlen=max_length, padding='post', truncating='post')
    return padded_sequence

def predict_sentiment(text):
    """Predicts the sentiment of a new text review."""
    print(f"Review: '{text}'")
    processed_text = preprocess_text(text)
    prediction = model.predict(processed_text, verbose=0)
    sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
    print(f"Prediction Score: {prediction[0][0]:.4f}")
    print(f"Sentiment: {sentiment}\n")

# --- 7. Test the Inference Function ---

print("\n--- Testing with new reviews ---")
# (TAKE SCREENSHOT 4 OF THESE PREDICTIONS)

predict_sentiment("This movie was absolutely fantastic! The acting was great and the plot was thrilling.")
predict_sentiment("I did not like this film. It was boring, slow, and the ending was terrible.")
predict_sentiment("The movie was just okay, not good but not bad either.")



#initial commit
