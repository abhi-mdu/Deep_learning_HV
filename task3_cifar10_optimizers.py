"""Task 3: CIFAR10 with different optimizers and techniques"""
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Load CIFAR10
(X_train_full, y_train_full), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
X_train_full = X_train_full / 255.0
X_test = X_test / 255.0
X_train, X_valid = X_train_full[:-5000], X_train_full[-5000:]
y_train, y_valid = y_train_full[:-5000], y_train_full[-5000:]

def build_model(use_bn=False):
    """Build DNN with 20 hidden layers of 100 neurons each"""
    model = tf.keras.Sequential([tf.keras.layers.Flatten(input_shape=[32, 32, 3])])
    
    for i in range(20):
        model.add(tf.keras.layers.Dense(100, kernel_initializer='he_normal'))
        if use_bn:
            model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Activation('elu'))
    
    model.add(tf.keras.layers.Dense(10, activation='softmax'))
    return model

# Part 1: Nadam with early stopping
print("="*60)
print("Part 1: Training with Nadam + Early Stopping")
print("="*60)

model = build_model()
model.compile(loss='sparse_categorical_crossentropy',
             optimizer='nadam',
             metrics=['accuracy'])

early_stop = tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
history_nadam = model.fit(X_train, y_train, epochs=100, batch_size=128,
                          validation_data=(X_valid, y_valid),
                          callbacks=[early_stop], verbose=1)

test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nNadam Test Accuracy: {test_acc:.4f}")

# Part 2: With Batch Normalization
print("\n" + "="*60)
print("Part 2: Training with Batch Normalization")
print("="*60)

model_bn = build_model(use_bn=True)
model_bn.compile(loss='sparse_categorical_crossentropy',
                optimizer='nadam',
                metrics=['accuracy'])

history_bn = model_bn.fit(X_train, y_train, epochs=50, batch_size=128,
                         validation_data=(X_valid, y_valid), verbose=1)

test_loss_bn, test_acc_bn = model_bn.evaluate(X_test, y_test)
print(f"\nBatch Norm Test Accuracy: {test_acc_bn:.4f}")

# Part 3: Different optimizers
print("\n" + "="*60)
print("Part 3: Comparing Different Optimizers")
print("="*60)

optimizers = {
    'SGD': tf.keras.optimizers.SGD(learning_rate=0.01),
    'SGD+Momentum': tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'SGD+Nesterov': tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
    'Adagrad': tf.keras.optimizers.Adagrad(learning_rate=0.01),
    'RMSprop': tf.keras.optimizers.RMSprop(learning_rate=0.001),
    'Adam': tf.keras.optimizers.Adam(learning_rate=0.001),
    'Nadam': tf.keras.optimizers.Nadam(learning_rate=0.001)
}

results = {}

for name, optimizer in optimizers.items():
    print(f"\nTraining with {name}...")
    
    model = build_model(use_bn=True)
    model.compile(loss='sparse_categorical_crossentropy',
                 optimizer=optimizer,
                 metrics=['accuracy'])
    
    history = model.fit(X_train, y_train, epochs=30, batch_size=128,
                       validation_data=(X_valid, y_valid), verbose=0)
    
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    
    results[name] = {
        'history': history.history,
        'test_acc': test_acc,
        'test_loss': test_loss
    }
    
    print(f"{name} - Test Accuracy: {test_acc:.4f}")

# Plot 1: Nadam vs Batch Norm comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(history_nadam.history['loss'], label='Nadam - Training', alpha=0.7)
ax1.plot(history_nadam.history['val_loss'], label='Nadam - Validation', alpha=0.7)
ax1.plot(history_bn.history['loss'], label='Nadam+BN - Training', alpha=0.7)
ax1.plot(history_bn.history['val_loss'], label='Nadam+BN - Validation', alpha=0.7)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Loss: Nadam vs Nadam+BatchNorm')
ax1.legend()
ax1.grid(True)

ax2.plot(history_nadam.history['accuracy'], label='Nadam - Training', alpha=0.7)
ax2.plot(history_nadam.history['val_accuracy'], label='Nadam - Validation', alpha=0.7)
ax2.plot(history_bn.history['accuracy'], label='Nadam+BN - Training', alpha=0.7)
ax2.plot(history_bn.history['val_accuracy'], label='Nadam+BN - Validation', alpha=0.7)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Accuracy: Nadam vs Nadam+BatchNorm')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('task3_batch_norm_comparison.png', dpi=300)

# Plot 2: Optimizer comparison
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle('CIFAR10: Optimizer Comparison (20 Hidden Layers, 100 Neurons Each)')

for idx, (name, result) in enumerate(results.items()):
    ax = axes[idx // 4, idx % 4]
    hist = result['history']
    
    ax.plot(hist['loss'], label='Training', alpha=0.7)
    ax.plot(hist['val_loss'], label='Validation', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{name}\nTest Acc: {result["test_acc"]:.3f}')
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig('task3_optimizer_comparison.png', dpi=300)

print("\n\nPlots saved!")
print("\n" + "="*60)
print("OPTIMIZER ANALYSIS")
print("="*60)
print("\n1. SGD (Gradient Descent):")
print("   - Slowest convergence, can get stuck in local minima")
print("   - Most basic optimizer, updates weights in direction of gradient")

print("\n2. SGD + Momentum:")
print("   - Faster than plain SGD, helps escape local minima")
print("   - Accumulates velocity in consistent gradient directions")

print("\n3. SGD + Nesterov:")
print("   - Improved momentum, looks ahead before computing gradient")
print("   - Often converges faster than standard momentum")

print("\n4. Adagrad:")
print("   - Adapts learning rate per parameter")
print("   - Can slow down too much in long training")

print("\n5. RMSprop:")
print("   - Fixes Adagrad's diminishing learning rate problem")
print("   - Good for non-stationary objectives")

print("\n6. Adam:")
print("   - Combines momentum and RMSprop")
print("   - Generally fast and reliable, widely used")

print("\n7. Nadam:")
print("   - Adam with Nesterov momentum")
print("   - Often performs best, especially with batch normalization")

print("\n\nBatch Normalization Impact:")
print("   - Faster convergence (can use higher learning rates)")
print("   - Acts as regularizer, reduces overfitting")
print("   - Makes network less sensitive to initialization")
print("   - Slight computational overhead per epoch")
