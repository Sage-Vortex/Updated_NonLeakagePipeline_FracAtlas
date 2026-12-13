import tensorflow as tf

adam = tf.keras.optimizers.Adam()
print(adam.get_config())