import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. Setup: Generate some synthetic data
X = np.linspace(-1, 1, 100).reshape(-1, 1).astype(np.float32)
# y = 3*X + 2, plus some random noise
y_true = (3 * X + 2 + np.random.normal(0, 0.1, size=X.shape)).astype(np.float32)

# 2. Define a simple Keras model (linear regression)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(units=1, input_shape=(1,))
])

# 3. Compile the model
model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.1), loss='mean_squared_error')

# 4. Train the model and store the training history
print("Training the model...")
history = model.fit(X, y_true, epochs=20, verbose=0) # Set verbose=0 to run quietly

# 5. Make predictions with the trained model
y_pred = model.predict(X)

# 6. Plot the results
plt.figure(figsize=(10, 5))

# Plot training data
plt.scatter(X, y_true, c='blue', label='True Data', alpha=0.7)

# Plot the model's predictions
plt.plot(X, y_pred, c='red', label='Model Predictions')

# Plot the actual ground truth line (optional, for comparison)
plt.plot(X, 3 * X + 2, c='green', linestyle='--', label='Ground Truth (3x + 2)')

plt.title('TensorFlow Linear Regression Example with Plot')
plt.xlabel('X value')
plt.ylabel('y value')
plt.legend()
plt.show()

# 7. Plot the training loss (optional)
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'])
plt.title('Model Loss During Training')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.show()

current_loss = model.evaluate(X, y_true, verbose=0)
print(f"Final loss on training data: {current_loss:1.4f}")
