"""Task 1: Train deep MLP on MNIST with >98% precision"""
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Load MNIST
(X_train_full, y_train_full), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train_full = X_train_full / 255.0
X_test = X_test / 255.0
X_train, X_valid = X_train_full[:-5000], X_train_full[-5000:]
y_train, y_valid = y_train_full[:-5000], y_train_full[-5000:]

# Learning rate finder
class ExponentialLearningRate(tf.keras.callbacks.Callback):
    def __init__(self, factor):
        self.factor = factor
        self.rates = []
        self.losses = []
    def on_batch_end(self, batch, logs):
        lr = float(self.model.optimizer.learning_rate.numpy())
        self.rates.append(lr)
        self.losses.append(logs['loss'])
        self.model.optimizer.learning_rate.assign(lr * self.factor)

# Build model for LR search
model_lr = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=[28, 28]),
    tf.keras.layers.Dense(300, activation='relu'),
    tf.keras.layers.Dense(100, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])
model_lr.compile(loss='sparse_categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])

print("Finding optimal learning rate...")
model_lr.optimizer.learning_rate.assign(1e-7)
expon_lr = ExponentialLearningRate(factor=1.005)
model_lr.fit(X_train, y_train, epochs=1, batch_size=128, callbacks=[expon_lr], verbose=0)

# Plot and find optimal LR
plt.figure(figsize=(10, 6))
plt.semilogx(expon_lr.rates, expon_lr.losses)
plt.xlabel('Learning Rate')
plt.ylabel('Loss')
plt.title('Learning Rate vs Loss')
plt.grid(True)
plt.savefig('task1_lr_finder.png', dpi=300)
plt.close()

# Find LR where loss starts increasing (better heuristic)
min_loss_idx = np.argmin(expon_lr.losses)
optimal_lr = expon_lr.rates[min_loss_idx] * 0.1
print(f"Optimal learning rate: {optimal_lr:.2e}")

# Build final model
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=[28, 28]),
    tf.keras.layers.Dense(300, activation='relu'),
    tf.keras.layers.Dense(100, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)  # Use fixed good LR
model.compile(loss='sparse_categorical_crossentropy', optimizer=optimizer, 
              metrics=['accuracy'])

# TensorBoard callback
log_dir = "logs/task1/" + datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_cb = tf.keras.callbacks.TensorBoard(log_dir=log_dir)

# Train model
print("\nTraining model...")
history = model.fit(X_train, y_train, epochs=30, batch_size=128,
                   validation_data=(X_valid, y_valid),
                   callbacks=[tensorboard_cb])

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {test_acc:.4f}")
print(f"\nTo view TensorBoard: tensorboard --logdir={log_dir}")

# Plot learning curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(history.history['loss'], label='Training Loss')
ax1.plot(history.history['val_loss'], label='Validation Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True)

ax2.plot(history.history['accuracy'], label='Training Accuracy')
ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.legend()
ax2.grid(True)
plt.tight_layout()
plt.savefig('task1_learning_curves.png', dpi=300)
print("Learning curves saved as 'task1_learning_curves.png'")
