import tensorflow as tf

# Define two constant tensors
a = tf.constant([2.5, 2])
b = tf.constant([3, 6], dtype=tf.float32)

# Perform an addition operation
total = tf.add(a, b)

# Print the result (TensorFlow in TF2.x and later uses eager execution by default)
print(total)
