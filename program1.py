"""Demonstrate basic TensorFlow tensor and variable operations."""

import numpy as np
import tensorflow as tf


@tf.function
def tensor_add(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    """Add two tensors using a TensorFlow graph function."""
    return x + y


def main() -> None:
    """Run the TensorFlow examples and print their results."""
    print("TensorFlow Version:", tf.__version__)

    # Create scalar, vector, matrix, and explicitly typed tensors.
    scalar = tf.constant(5)
    vector = tf.constant([1, 2, 3, 4])
    matrix = tf.constant([[1, 2], [3, 4]])
    float_tensor = tf.constant([1, 2, 3], dtype=tf.float32)
    print("Scalar:", scalar)
    print("Vector:", vector)
    print("Matrix:", matrix)
    print("Float tensor:", float_tensor)

    # Inspect tensor attributes.
    attribute_tensor = tf.constant([[10, 20], [30, 40]])
    print("Shape:", attribute_tensor.shape)
    print("Data type:", attribute_tensor.dtype)
    print("Rank (dimensions):", int(tf.rank(attribute_tensor).numpy()))

    # Basic element-wise arithmetic.
    left = tf.constant([2, 4, 6])
    right = tf.constant([1, 3, 5])
    print("Addition:", tf.add(left, right))
    print("Subtraction:", tf.subtract(left, right))
    print("Multiplication:", tf.multiply(left, right))
    print("Division:", tf.divide(left, right))

    # Matrix multiplication and transpose.
    matrix_a = tf.constant([[1, 2], [3, 4]])
    matrix_b = tf.constant([[5, 6], [7, 8]])
    print("Matrix multiplication:\n", tf.matmul(matrix_a, matrix_b))
    print("Transpose:\n", tf.transpose(matrix_a))

    # Reshape a six-element vector into a 2-by-3 matrix.
    values = tf.constant([1, 2, 3, 4, 5, 6])
    print("Reshaped tensor:\n", tf.reshape(values, (2, 3)))

    # Convert between NumPy arrays and TensorFlow tensors.
    np_array = np.array([10, 20, 30])
    tensor = tf.convert_to_tensor(np_array)
    print("Tensor:", tensor)
    print("NumPy array:", tensor.numpy())

    # Create and update a TensorFlow variable.
    variable = tf.Variable([1.0, 2.0, 3.0])
    print("Initial variable:", variable)
    variable.assign([4.0, 5.0, 6.0])
    print("Updated variable:", variable)

    # Call the graph-compiled addition function.
    print("tf.function addition:", tensor_add(tf.constant(10), tf.constant(20)))


if __name__ == "__main__":
    main()
