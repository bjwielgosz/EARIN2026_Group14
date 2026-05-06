from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


class Layer(ABC):
    """Basic building block of the neural network."""

    def __init__(self) -> None:
        self._learning_rate = 0.01

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward propagation through this layer."""
        raise NotImplementedError

    @abstractmethod
    def backward(self, output_error_derivative: np.ndarray) -> np.ndarray:
        """Backward propagation through this layer."""
        raise NotImplementedError

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, learning_rate: float) -> None:
        assert learning_rate < 1, (
            f"Given learning_rate={learning_rate} is larger than 1"
        )
        assert learning_rate > 0, (
            f"Given learning_rate={learning_rate} is smaller than 0"
        )
        self._learning_rate = learning_rate


class FullyConnected(Layer):
    """Fully connected layer: y = x @ W + b."""

    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

        # He initialization used here
        scale = np.sqrt(2.0 / input_size)
        self.weights = (np.random.randn(input_size, output_size) * scale).astype(
            np.float32
        )
        self.bias = np.zeros((1, output_size), dtype=np.float32)

        self.input = None

    #y = xw + b
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.input = x
        return x @ self.weights + self.bias

    def backward(self, output_error_derivative: np.ndarray) -> np.ndarray:
        # Use old weights to compute the gradient for the previous layer
        weights_before_update = self.weights.copy()

        weights_grad = self.input.T @ output_error_derivative # pyright: ignore[reportOptionalMemberAccess]
        bias_grad = np.sum(output_error_derivative, axis=0, keepdims=True)

        # SGD update
        #W = W - learning_rate * dW
        #b = b - learning_rate * db
        self.weights -= self.learning_rate * weights_grad
        self.bias -= self.learning_rate * bias_grad

        # Return dL/dx for the previous layer
        return output_error_derivative @ weights_before_update.T


class ReLU(Layer):
    #ReLU activation: max(0, x)

    def __init__(self) -> None:
        super().__init__()
        self.input = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.input = x
        return np.maximum(0, x)

    def backward(self, output_error_derivative: np.ndarray) -> np.ndarray:
        return output_error_derivative * (self.input > 0)# pyright: ignore[reportOptionalOperand] #here (self.input > 0) is a boolean matrix


def softmax(logits: np.ndarray) -> np.ndarray:
    #in order to avoid a value be something like e^(1000), here use shifted logits
    
    shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted_logits)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def mse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    diff = y_pred - y_true
    #(diff **2 ) makes stronger penalty when the error is larger 
    return float(np.mean(np.sum(diff ** 2, axis=1)))


def mse_derivative(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    batch_size = y_true.shape[0]
    return 2.0 * (y_pred - y_true) / batch_size#Since the loss is averaged over the batch, the gradient must also be averaged.


def mae(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Mean absolute error, averaged over samples."""
    diff = y_pred - y_true
    return float(np.mean(np.sum(np.abs(diff), axis=1)))


def mae_derivative(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    batch_size = y_true.shape[0]
    return np.sign(y_pred - y_true) / batch_size


def cross_entropy(y_pred: np.ndarray, y_true: np.ndarray) -> float:

    probabilities = softmax(y_pred)
    eps = 1e-12
    probabilities = np.clip(probabilities, eps, 1.0 - eps)#avoid log(0)

    return float(-np.mean(np.sum(y_true * np.log(probabilities), axis=1)))#loss = log(p)


def cross_entropy_derivative(y_pred: np.ndarray, y_true: np.ndarray,) -> np.ndarray:

    batch_size = y_true.shape[0]
    return (softmax(y_pred) - y_true) / batch_size#d(L)/d(logits) = softmax(logits) - y_true


class Loss:
    #Wrapper around a loss function and its derivative
    def __init__(
        self,
        loss_function: Callable[[np.ndarray, np.ndarray], float],
        loss_function_derivative: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        self.loss_function = loss_function
        self.loss_function_derivative = loss_function_derivative

    def loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return self.loss_function(y_pred, y_true)

    def loss_derivative(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
    ) -> np.ndarray:
        return self.loss_function_derivative(y_pred, y_true)


class Network:

    def __init__(self, layers: List[Layer], learning_rate: float) -> None:
        self.layers = layers#layers is a list
        self.learning_rate = learning_rate
        self.loss = None

    def compile(self, loss: Loss) -> None:
        self.loss = loss

        for layer in self.layers:
            layer.learning_rate = self.learning_rate

    def __call__(self, x: np.ndarray) -> np.ndarray:
        #Forward propagation through all layers
        output = x

        for layer in self.layers:
            output = layer.forward(output)

        return output

    def fit(
        self,
        x_train: np.ndarray,#train data
        y_train: np.ndarray,#train labels
        epochs: int,
        learning_rate: float = None,
        batch_size: int = 128,
        verbose: int = 0,
        shuffle: bool = True,
    ) -> List[float]:
        #Train the network and return the average loss for each epoch
        if self.loss is None:
            raise ValueError("Call compile(loss) before fit().")

        if learning_rate is not None:
            self.learning_rate = learning_rate
            for layer in self.layers:
                layer.learning_rate = learning_rate

        losses = []#Record the average loss for each epoch to facilitate drawing the loss curve later
        n_samples = x_train.shape[0]

        for epoch in range(epochs):
            if shuffle:
                indices = np.random.permutation(n_samples)
                x_train_epoch = x_train[indices]
                y_train_epoch = y_train[indices]
            else:
                x_train_epoch = x_train
                y_train_epoch = y_train

            epoch_loss_sum = 0.0

            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                x_batch = x_train_epoch[start:end]
                y_batch = y_train_epoch[start:end]

                # Forward.
                y_pred = self(x_batch)

                # Loss.
                batch_loss = self.loss.loss(y_pred, y_batch)
                epoch_loss_sum += batch_loss * x_batch.shape[0]

                # Backward.
                error_derivative = self.loss.loss_derivative(y_pred, y_batch)

                for layer in reversed(self.layers):
                    error_derivative = layer.backward(error_derivative)

            epoch_loss = epoch_loss_sum / n_samples
            losses.append(epoch_loss)

            if verbose:
                print(f"Epoch {epoch + 1:02d}/{epochs}, loss = {epoch_loss:.6f}")

        return losses


def one_hot_encode(y: np.ndarray, n_classes: int = 10) -> np.ndarray:
    return np.eye(n_classes, dtype=np.float32)[y]


def load_mnist(
    max_train_samples: int = None,
    max_test_samples: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    dataset = fetch_openml("mnist_784", version=1, as_frame=False)

    x = np.asarray(dataset.data, dtype=np.float32) / 255.0
    y = np.asarray(dataset.target, dtype=np.int64)

    x_train, x_test, y_train_labels, y_test_labels = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=0,
        stratify=y,
    )

    if max_train_samples is not None:
        rng = np.random.default_rng(0)
        indices = rng.choice(
            x_train.shape[0],
            size=max_train_samples,
            replace=False,
        )
        x_train = x_train[indices]
        y_train_labels = y_train_labels[indices]

    if max_test_samples is not None:
        rng = np.random.default_rng(1)
        indices = rng.choice(
            x_test.shape[0],
            size=max_test_samples,
            replace=False,
        )
        x_test = x_test[indices]
        y_test_labels = y_test_labels[indices]

    y_train = one_hot_encode(y_train_labels)
    y_test = one_hot_encode(y_test_labels)

    return x_train, x_test, y_train, y_test


def build_network(architecture: List[int], learning_rate: float) -> Network:

    layers = []

    for i in range(len(architecture) - 1):
        layers.append(FullyConnected(architecture[i], architecture[i + 1]))

        if i < len(architecture) - 2:
            layers.append(ReLU())

    return Network(layers=layers, learning_rate=learning_rate)


def accuracy(network: Network, x: np.ndarray, y_true: np.ndarray) -> float:
    logits = network(x)

    y_pred_labels = np.argmax(logits, axis=1)
    y_true_labels = np.argmax(y_true, axis=1)

    return float(np.mean(y_pred_labels == y_true_labels))


def get_loss(loss_name: str) -> Loss:
    losses = {
        "MSE": Loss(mse, mse_derivative),
        "MAE": Loss(mae, mae_derivative),
        "CrossEntropy": Loss(cross_entropy, cross_entropy_derivative),
    }

    return losses[loss_name]


def run_experiment(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    architecture: List[int],
    loss_name: str,
    seed: int,
    epochs: int,
    learning_rate: float,
    batch_size: int,
) -> Tuple[List[float], float]:
    np.random.seed(seed)

    network = build_network(architecture, learning_rate)
    network.compile(get_loss(loss_name))

    train_losses = network.fit(
        x_train,
        y_train,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        verbose=0,
        shuffle=True,
    )

    test_accuracy = accuracy(network, x_test, y_test)

    return train_losses, test_accuracy


def plot_mean_loss_curves(
    results: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    architecture_name: str,
    epochs: int,
) -> None:
    plt.figure(figsize=(8, 5))

    x_axis = np.arange(1, epochs + 1)

    for loss_name, values in results[architecture_name].items():
        mean_curve = values["mean_curve"]
        std_curve = values["std_curve"]

        plt.plot(x_axis, mean_curve, label=loss_name)
        plt.fill_between(
            x_axis,
            mean_curve - std_curve,
            mean_curve + std_curve,
            alpha=0.2,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title(f"Training loss curves - {architecture_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"loss_curves_{architecture_name}.png", dpi=300)
    plt.show()


def main() -> None:

    max_train_samples = None
    max_test_samples = None

    epochs = 10
    learning_rate = 0.01
    batch_size = 128

    seeds = [0, 1, 2]
    loss_names = ["MSE", "MAE", "CrossEntropy"]

    architectures = {
        "arch_1_784_128_64_10": [784, 128, 64, 10],
        "arch_2_784_256_128_64_10": [784, 256, 128, 64, 10],
    }

    x_train, x_test, y_train, y_test = load_mnist(
        max_train_samples=max_train_samples,
        max_test_samples=max_test_samples,
    )

    results = {}

    for architecture_name, architecture in architectures.items():
        results[architecture_name] = {}

        print("\n" + "=" * 80)
        print(f"Architecture: {architecture_name} -> {architecture}")
        print("=" * 80)

        for loss_name in loss_names:
            all_curves = []
            all_accuracies = []

            for seed in seeds:
                print(f"Running loss={loss_name}, seed={seed}...")

                losses, test_acc = run_experiment(
                    x_train=x_train,
                    x_test=x_test,
                    y_train=y_train,
                    y_test=y_test,
                    architecture=architecture,
                    loss_name=loss_name,
                    seed=seed,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    batch_size=batch_size,
                )

                all_curves.append(losses)
                all_accuracies.append(test_acc)

                print(
                    f"  seed={seed}, final_loss={losses[-1]:.6f}, "
                    f"test_accuracy={test_acc:.4f}"
                )

            all_curves = np.asarray(all_curves)
            all_accuracies = np.asarray(all_accuracies)

            results[architecture_name][loss_name] = {
                "mean_curve": np.mean(all_curves, axis=0),
                "std_curve": np.std(all_curves, axis=0),
                "mean_accuracy": np.mean(all_accuracies),
                "std_accuracy": np.std(all_accuracies),
            }

            print(
                f"{loss_name}: accuracy = "
                f"{np.mean(all_accuracies):.4f} ± {np.std(all_accuracies):.4f}"
            )

        plot_mean_loss_curves(results, architecture_name, epochs)

    print("\nFinal summary:")
    print("-" * 80)
    print(f"{'Architecture':35s} {'Loss':15s} {'Accuracy mean ± std'}")
    print("-" * 80)

    for architecture_name, loss_results in results.items():
        for loss_name, values in loss_results.items():
            mean_acc = values["mean_accuracy"]
            std_acc = values["std_accuracy"]

            print(
                f"{architecture_name:35s} "
                f"{loss_name:15s} "
                f"{mean_acc:.4f} ± {std_acc:.4f}"
            )


if __name__ == "__main__":
    main()