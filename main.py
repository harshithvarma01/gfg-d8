import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

def summarize_shapes(X_train, y_train, X_test, y_test):
    print("Train images:", X_train.shape, "Train labels:", y_train.shape)
    print("Test  images:", X_test.shape, "Test  labels:", y_test.shape)

def plot_history(histories, titles=None, figsize=(12,5)):
    plt.style.use("seaborn")
    fig, axes = plt.subplots(1,2,figsize=figsize)
    for name, hist in histories.items():
        axes[0].plot(hist.history['accuracy'], label=f"{name} train")
        axes[0].plot(hist.history.get('val_accuracy', []), linestyle='--', label=f"{name} val")
        axes[1].plot(hist.history['loss'], label=f"{name} train")
        axes[1].plot(hist.history.get('val_loss', []), linestyle='--', label=f"{name} val")
    axes[0].set_title("Accuracy"); axes[1].set_title("Loss")
    axes[0].legend(); axes[1].legend()
    plt.tight_layout(); plt.show()

def plot_confusion(y_true, y_pred, class_names=None, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(title); plt.ylabel('Actual'); plt.xlabel('Predicted'); plt.tight_layout(); plt.show()

def show_sample_predictions(images, true_labels, pred_labels, class_names, num=25):
    idxs = np.random.choice(len(images), min(num, len(images)), replace=False)
    cols = int(np.sqrt(num))
    rows = int(np.ceil(num/cols))
    plt.figure(figsize=(cols*2, rows*2))
    for i, idx in enumerate(idxs):
        plt.subplot(rows, cols, i+1)
        im = images[idx]
        if im.shape[-1] == 1: plt.imshow(im.reshape(im.shape[0], im.shape[1]), cmap='gray')
        else: plt.imshow(im.astype(np.uint8))
        t = class_names[true_labels[idx]] if class_names else str(true_labels[idx])
        p = class_names[pred_labels[idx]] if class_names else str(pred_labels[idx])
        color = 'green' if true_labels[idx] == pred_labels[idx] else 'red'
        plt.title(f"T:{t}\nP:{p}", color=color, fontsize=8)
        plt.axis('off')
    plt.tight_layout(); plt.show()

# ---------------------------
# Model builders (parametrized)
# ---------------------------
def build_ann(input_shape, num_classes):
    model = keras.Sequential([
        keras.layers.Flatten(input_shape=input_shape),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_basic_cnn(input_shape, num_classes):
    model = keras.Sequential([
        keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        keras.layers.MaxPooling2D((2,2)),
        keras.layers.Conv2D(64, (3,3), activation='relu'),
        keras.layers.MaxPooling2D((2,2)),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_deeper_cnn(input_shape, num_classes):
    model = keras.Sequential([
        keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D((2,2)),
        keras.layers.Dropout(0.25),

        keras.layers.Conv2D(64, (3,3), activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D((2,2)),
        keras.layers.Dropout(0.25),

        keras.layers.Conv2D(128, (3,3), activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D((2,2)),
        keras.layers.Dropout(0.25),

        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),

        keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ---------------------------
# Training helper
# ---------------------------
def train_with_callbacks(model, X_train, y_train, X_val, y_val, fname, epochs=30, batch_size=64):
    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    mc = keras.callbacks.ModelCheckpoint(filepath=fname, monitor='val_loss', save_best_only=True, save_weights_only=True, verbose=1)
    hist = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs, batch_size=batch_size, callbacks=[es, mc], verbose=2)
    return hist

# ---------------------------
# Fashion-MNIST workflow
# ---------------------------
def run_fashion_mnist():
    print("\n=== Running Fashion-MNIST pipeline ===")
    (X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
    # normalize
    X_train = X_train.astype('float32')/255.0
    X_test = X_test.astype('float32')/255.0
    # reshape to (H,W,1)
    X_train = X_train.reshape(-1,28,28,1); X_test = X_test.reshape(-1,28,28,1)
    # one-hot labels
    num_classes = 10
    y_train_oh = keras.utils.to_categorical(y_train, num_classes)
    y_test_oh  = keras.utils.to_categorical(y_test, num_classes)
    summarize_shapes(X_train, y_train_oh, X_test, y_test_oh)

    input_shape = (28,28,1)
    class_names = ['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']

    ann = build_ann(input_shape, num_classes)
    basic_cnn = build_basic_cnn(input_shape, num_classes)
    deeper_cnn = build_deeper_cnn(input_shape, num_classes)

    # filenames
    os.makedirs('weights', exist_ok=True)
    w_ann = 'weights/best_ann_fashion.weights.h5'
    w_basic = 'weights/best_basic_cnn_fashion.weights.h5'
    w_deeper = 'weights/best_deeper_cnn_fashion.weights.h5'

    # train (you can comment out models you don't want to train)
    hist_ann = train_with_callbacks(ann, X_train, y_train_oh, X_test, y_test_oh, w_ann)
    hist_basic = train_with_callbacks(basic_cnn, X_train, y_train_oh, X_test, y_test_oh, w_basic)
    hist_deeper = train_with_callbacks(deeper_cnn, X_train, y_train_oh, X_test, y_test_oh, w_deeper)

    # load best weights & evaluate
    ann.load_weights(w_ann); basic_cnn.load_weights(w_basic); deeper_cnn.load_weights(w_deeper)
    l_ann, a_ann = ann.evaluate(X_test, y_test_oh, verbose=0)
    l_b, a_b = basic_cnn.evaluate(X_test, y_test_oh, verbose=0)
    l_d, a_d = deeper_cnn.evaluate(X_test, y_test_oh, verbose=0)
    print(f"Fashion test results -> ANN: {a_ann:.4f}, BasicCNN: {a_b:.4f}, DeeperCNN: {a_d:.4f}")

    # plot histories
    plot_history({'ANN': hist_ann, 'Basic CNN': hist_basic, 'Deeper CNN': hist_deeper})

    # Confusion matrices for best model (Basic CNN often best)
    preds_basic = np.argmax(basic_cnn.predict(X_test), axis=1)
    plot_confusion(y_test.flatten(), preds_basic, class_names, title="Fashion-MNIST Basic CNN Confusion Matrix")

    # sample predictions
    show_sample_predictions(X_test, y_test.flatten(), preds_basic, class_names, num=25)

# ---------------------------
# CIFAR-100 workflow
# ---------------------------
def run_cifar100():
    print("\n=== Running CIFAR-100 pipeline ===")
    (X_train, y_train), (X_test, y_test) = keras.datasets.cifar100.load_data()
    # normalize to [0,1]
    X_train = (X_train.astype('float32')/255.0); X_test = (X_test.astype('float32')/255.0)
    num_classes = 100
    y_train_oh = keras.utils.to_categorical(y_train, num_classes)
    y_test_oh  = keras.utils.to_categorical(y_test, num_classes)
    summarize_shapes(X_train, y_train_oh, X_test, y_test_oh)

    input_shape = X_train.shape[1:]  # (32,32,3)
    # For CIFAR-100 an ANN is not appropriate but kept for comparison (flattened)
    ann = build_ann(input_shape, num_classes)
    basic_cnn = build_basic_cnn(input_shape, num_classes)
    deeper_cnn = build_deeper_cnn(input_shape, num_classes)

    os.makedirs('weights', exist_ok=True)
    w_ann = 'weights/best_ann_cifar100.weights.h5'
    w_basic = 'weights/best_basic_cnn_cifar100.weights.h5'
    w_deeper = 'weights/best_deeper_cnn_cifar100.weights.h5'

    # train (reduce epochs if slow)
    # NOTE: training CIFAR-100 can be slow on CPU; consider using GPU
    hist_ann = train_with_callbacks(ann, X_train, y_train_oh, X_test, y_test_oh, w_ann, epochs=20, batch_size=128)
    hist_basic = train_with_callbacks(basic_cnn, X_train, y_train_oh, X_test, y_test_oh, w_basic, epochs=30, batch_size=128)
    hist_deeper = train_with_callbacks(deeper_cnn, X_train, y_train_oh, X_test, y_test_oh, w_deeper, epochs=30, batch_size=128)

    # load best and evaluate
    ann.load_weights(w_ann); basic_cnn.load_weights(w_basic); deeper_cnn.load_weights(w_deeper)
    l_ann, a_ann = ann.evaluate(X_test, y_test_oh, verbose=0)
    l_b, a_b = basic_cnn.evaluate(X_test, y_test_oh, verbose=0)
    l_d, a_d = deeper_cnn.evaluate(X_test, y_test_oh, verbose=0)
    print(f"CIFAR-100 test results -> ANN: {a_ann:.4f}, BasicCNN: {a_b:.4f}, DeeperCNN: {a_d:.4f}")

    # plot histories
    plot_history({'ANN': hist_ann, 'Basic CNN': hist_basic, 'Deeper CNN': hist_deeper})

    # confusion and samples using best (likely deeper) model
    preds_deeper = np.argmax(deeper_cnn.predict(X_test), axis=1)
    # CIFAR-100 class names are available via keras.datasets.cifar100.load_data(label_mode='fine') mapping,

    plot_confusion(y_test.flatten(), preds_deeper, class_names=None, title="CIFAR-100 Deeper CNN Confusion Matrix")
    show_sample_predictions(X_test, y_test.flatten(), preds_deeper, class_names=None, num=25)

if __name__ == "__main__":
    run_fashion_mnist()
    run_cifar100()
