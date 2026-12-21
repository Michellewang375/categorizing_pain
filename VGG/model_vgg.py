# create VGG network
import tensorflow._api.v2.compat.v1 as tf
tf.disable_v2_behavior()

class VGG():

  def _max_pool(self, net, name):
    return tf.compat.v1.layers.max_pooling2d(net, pool_size=[2, 2], strides=[2, 2], padding='same', name=name)

  def _conv_layer(self, net, filters, activation=tf.nn.relu, name=None):
    return tf.compat.v1.layers.conv2d(net, filters=filters, kernel_size=[3, 3], strides=[1, 1], padding='same',
                     activation=activation,
                     kernel_initializer=tf.truncated_normal_initializer(stddev=0.1),
                     name=name)
# filter(dimensionality of the output space)
# kernel_size(height and width of the convo) strides()
# padding(valid = no padding/same = padding with zeros evenly to the left/right or up/down of the input)

  def _bn_layer(self, net, training, name):
    # batch normalization
    return tf.compat.v1.layers.batch_normalization(
      net, training=training, name=name)

  def _dropout_layer(self, net, dropout_prob, training, name):
    return tf.compat.v1.layers.dropout(net, rate=dropout_prob, training=training, name=name)

  def _fc_layer(self, net, num_classes, name):
    # fully connected
    return tf.compat.v1.layers.dense(net, num_classes, activation=tf.nn.relu, name=name)

  def _conv_fc_layer(self, net, filters, kernel_size, padding='same', activation=None, name=None):
    return tf.compat.v1.layers.conv2d(net, filters=filters, kernel_size=kernel_size, strides=[1, 1], padding=padding,
                     activation=activation,
                     kernel_initializer=tf.truncated_normal_initializer(stddev=0.1),
                     name=name)


  def predict(self, input, num_classes, dropout_prob=0.5, training=True, scope=None):
    with tf.compat.v1.variable_scope(scope, 'VGG', [input]):
      net = self._conv_layer(input, 16, name="conv1_1")         # 48x48x16

      net = self._max_pool(net, 'pool1')            # 24x24x16

      net = self._conv_layer(net, 32, name="conv2_1")  # 24x24x32

      net = self._max_pool(net, 'pool2')  # 12x12x32

      net = self._conv_layer(net, 64, name="conv3_1")  # 12x12x32

      net = self._max_pool(net, 'pool3')  # 6x6x32

      net = self._conv_layer(net, 128, name="conv4_1")  # 6x6x128

      net = self._max_pool(net, 'pool4')  # 3x3x128

      net = self._conv_fc_layer(net, 1024, [3, 3], 'valid', tf.nn.relu, name="fc5")  # 1x1x1024
      net = self._dropout_layer(net, dropout_prob, training, 'dp5')

      net = self._conv_fc_layer(net, 1024, [1, 1], activation=tf.nn.relu, name="fc6")  # 1x1x1024
      net = self._dropout_layer(net, dropout_prob, training, 'dp6')

      net = self._conv_fc_layer(net, num_classes, [1, 1], name="fc7")   # 1x1 x num_classes

      net = tf.squeeze(net, [1, 2], name='fc7/squeezed')

      net = tf.nn.softmax(net, name="prob")

      return net



