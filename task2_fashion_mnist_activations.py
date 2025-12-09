"""Task 2: Fashion MNIST with 100 hidden layers using different activations"""
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load Fashion MNIST
(X_train_full, y_train_full), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
X_train_full = X_train_full / 255.0
X_test = X_test / 255.0
X_train, X_valid = X_train_full[:-5000], X_train_full[-5000:]
y_train, y_valid = y_train_full[:-5000], y_train_full[-5000:]

activations = ['sigmoid', 'relu', 'elu', 'selu']
results = {}

for activation in activations:
    print(f"\n{'='*60}")
    print(f"Training with {activation.upper()} activation")
    print('='*60)
    
    # Build model with 100 hidden layers
    model = tf.keras.Sequential([tf.keras.layers.Flatten(input_shape=[28, 28])])
    
    for i in range(100):
        if activation == 'selu':
            model.add(tf.keras.layers.Dense(30, activation=activation,
                                           kernel_initializer='lecun_normal'))
        else:
            model.add(tf.keras.layers.Dense(30, activation=activation))
    
    model.add(tf.keras.layers.Dense(10, activation='softmax'))
    
    model.compile(loss='sparse_categorical_crossentropy',
                 optimizer='adam',
                 metrics=['accuracy'])
    
    # Train for fewer epochs due to depth
    history = model.fit(X_train, y_train, epochs=10, batch_size=128,
                       validation_data=(X_valid, y_valid), verbose=1)
    
    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    
    results[activation] = {
        'history': history.history,
        'test_acc': test_acc,
        'test_loss': test_loss
    }
    
    print(f"\n{activation.upper()} Results:")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")

# Plot comparison
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Fashion MNIST: 100 Hidden Layers - Activation Function Comparison')

for idx, activation in enumerate(activations):
    ax = axes[idx // 2, idx % 2]
    hist = results[activation]['history']
    
    ax.plot(hist['loss'], label='Training Loss', alpha=0.7)
    ax.plot(hist['val_loss'], label='Validation Loss', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{activation.upper()} - Test Acc: {results[activation]["test_acc"]:.3f}')
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig('task2_activation_comparison.png', dpi=300)
print("\n\nComparison plot saved as 'task2_activation_comparison.png'")

# Print analysis
print("\n" + "="*60)
print("VANISHING/EXPLODING GRADIENTS ANALYSIS")
print("="*60)
print("\n1. SIGMOID:")
print("   - Suffers from severe vanishing gradients")
print("   - Gradients become very small in deep networks")
print("   - Saturates at 0 and 1, causing gradient to approach 0")

print("\n2. RELU:")
print("   - Helps with vanishing gradients (gradient is 1 for positive values)")
print("   - Can suffer from 'dying ReLU' problem")
print("   - May have exploding gradients without proper initialization")

print("\n3. ELU:")
print("   - Smoother than ReLU, helps with vanishing gradients")
print("   - Negative values help push mean activations closer to 0")
print("   - Better than ReLU but slower to compute")

print("\n4. SELU:")
print("   - Self-normalizing, designed to prevent vanishing/exploding gradients")
print("   - Best performance with LeCun initialization")
print("   - Maintains mean 0 and variance 1 through layers")
