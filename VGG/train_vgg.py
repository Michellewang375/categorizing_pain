# import tensorflow as tf (搭建层级的框架 (a model))
import os
from model_vgg import VGG
import numpy as np
import tensorflow._api.v2.compat.v1 as tf #也是tensorflow但是版本不同
tf.disable_v2_behavior() #disables the use of tensorflow2(the other 版本）


TYPE = ['anger', 'disgust', 'fear', 'happy', 'sad', 'suprised', 'normal', 'pain']
train_datasets = 'data/Training'
validation_datasets = 'data/PrivateTest'
learning_rate = 1e-4
decay_steps = 5000
decay_rate = 0.9
summary_path = 'summary'
epoch = 50
steps = 1000
model_path = 'model/vgg'
batch_size = 200

# checks if the path model_path exists, if not, create a directory/file named model_path
if not os.path.exists(model_path):
    os.mkdir(model_path)
# checks if the path summary_path exists, if not, create a directory/file named summary_path
if not os.path.exists(summary_path):
    os.mkdir(summary_path)

# convert to grayscale
def _parse_function(filename, label):
    print(filename)
    image_string = tf.io.read_file(filename)
    image_decoded = tf.cond(
        tf.image.is_jpeg(image_string),
        lambda: tf.image.decode_jpeg(image_string, channels=3), #channels=3 outputs RBG (1=output grayscale, 0=use the number of channels in the JPEG-encoded image)
        lambda: tf.image.decode_png(image_string, channels=3))
    image_gray = tf.image.rgb_to_grayscale(image_decoded)
    image_gray = tf.cast(image_gray, tf.float32) / 255.0
    # tf.cast(cast tesnor to new type)
    # divide by 255(white) to convert to different shades of gray

    label = tf.one_hot(label, len(TYPE))
    # tf.one_hot = returns a one-hot tensor(a tensor which all the values at index(s) where i=j and i!=j is same)
    return image_gray, label

def create_dataset(filenames, labels, batch_size=batch_size, is_shuffle=True, n_repeats=-1, func_map=_parse_function):
    """create dataset for train and validation dataset"""

    dataset = tf.data.Dataset.from_tensor_slices((tf.constant(filenames), tf.constant(labels))) #get the slices of an array
    dataset = dataset.map(func_map)
    if is_shuffle:
        dataset = dataset.shuffle(buffer_size=1000 + 3 * batch_size) #buffer_size(can affect the randomness of dataset, hence the order in which elements are produced)
    dataset = dataset.batch(batch_size).repeat(n_repeats)
    return dataset



# train data
filenames_t = []
labels_t = []
for index, type in enumerate(TYPE):
    file_list = [os.path.join(train_datasets,  str(index) + '/' + file)
                 # because index can take numbers as input, convert each file into num
                 for file in os.listdir(os.path.join(train_datasets, str(index)))
                 if file.endswith('jpg')]
    # anger(0), disgust(1), fear(2), happy(3), normal(4),  pain(5), sad(6), suprised(7)
    filenames_t += file_list
    num = len(file_list)
    labels_t += [index for i in range(num)]
    print('1111111111111111')

randnum = np.random.randint(0, 100)
np.random.seed(randnum) #initialize the random number generator(RNG), RNG needs a num to start with( a seed  val), to be able to generate a random num
np.random.shuffle(filenames_t)
np.random.seed(randnum)
np.random.shuffle(labels_t)

train_dataset = create_dataset(filenames_t, labels_t)

# validation data
filenames_v = []
labels_v = []
for index, type in enumerate(TYPE): #enumberate(adds a counter to an iterable)
    file_list = [os.path.join(validation_datasets, str(index) + '/' + file)
                 for file in os.listdir(os.path.join(validation_datasets, str(index)))
                 if file.endswith('jpg')]
    filenames_v += file_list
    num = len(file_list)
    labels_v += [index for i in range(num)]

# randomly get data
randnum = np.random.randint(0, 100)
np.random.seed(randnum)
np.random.shuffle(filenames_v)
np.random.seed(randnum)
np.random.shuffle(labels_v)
val_dataset = create_dataset(filenames_v, labels_v)

# 创建一个feedable iterator
handle = tf.placeholder(tf.string, [])
train_mode = tf.placeholder(tf.bool)
keep_prob = tf.placeholder(tf.float32, [])

feed_iterator = tf.data.Iterator.from_string_handle(handle, train_dataset.output_types,
                                                  train_dataset.output_shapes)
# from_string_handle(creates a new, uninitialized Iterator based on the given handle)
images, labels = feed_iterator.get_next()

# 创建不同的iterator
train_iterator = train_dataset.make_one_shot_iterator()
val_iterator = val_dataset.make_initializable_iterator()

model = VGG()

logits = model.predict(input=images, num_classes=len(TYPE), dropout_prob=keep_prob, training=train_mode)

loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=labels, logits=logits))
# computes the mean of elements

correct_prediction = tf.equal(tf.argmax(logits, 1), tf.argmax(labels, 1))
# tf.equals(returns truth value of (x == y) element-wise)
# tf.argmax(returns the index with the largest value across axes of a tensor)

accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))

global_step = tf.get_variable("global_step", [], initializer=tf.constant_initializer(0.0), trainable=False)

lr = tf.train.exponential_decay(learning_rate, global_step, decay_steps, decay_rate, staircase=True)

update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
# GraphKeys - a classification of images, data and data on images; this type of classification is called GraphKeys

with tf.control_dependencies(update_ops):
    optimizer = tf.train.AdamOptimizer(lr, name='optimizer').minimize(loss, global_step=global_step)
    # AdamOptimizer - optimizer that implements the Adam algorithm
for v in tf.all_variables():
    print(v.name)
    if 'batch_normalization' in v.name:
        tf.summary.histogram(v.name, v)
tf.summary.scalar('learn_rate', lr)
# tf.summary.scalar - outputs a summary protocol buffer containing a single scalar value
# scalar - contains a single value, and no "axes"
tf.summary.scalar('accuracy', accuracy)
tf.summary.scalar('loss', loss)

merged = tf.summary.merge_all()

writer = tf.summary.FileWriter(summary_path)
# write out summary path

saver = tf.train.Saver(max_to_keep=5)
# 保存 trained data, keep biggest data

init_op = tf.global_variables_initializer()
# will take out all variables from variable list and convert into op group

with tf.Session() as sess, open('train.log', 'w') as log:
    # 生成对应的handle
    sess.run(init_op)
    train_handle = sess.run(train_iterator.string_handle())
    val_handle = sess.run(val_iterator.string_handle())

    # 训练 (training)
    for n in range(epoch):
        for i in range(steps):

            g_step_, loss_, acc_, train_summary, _ = sess.run([global_step, loss, accuracy, merged, optimizer],
                                                              feed_dict={handle: train_handle, keep_prob: 0.5, train_mode: True})

            print("step:{} loss:{:.2f}, accuracy:{:.2f}".format(g_step_, loss_, acc_))
            log.write("step:{} loss:{:.2f}, accuracy:{:.2f}".format(g_step_, loss_, acc_))
            if g_step_ % 100 == 0:
                writer.add_summary(train_summary, g_step_)
        # 验证 (testing)
        sess.run(val_iterator.initializer)
        # sess.run - the difference between the label of the tested data and the actual label
        acc_sum = .0
        for j in range(10):
            acc_ = sess.run(accuracy, feed_dict={handle: val_handle,  keep_prob: 0.5, train_mode: False})
            # a dictionary that keeps some parameters
            acc_sum += acc_
        print("@@@  Validation--accuracy:{}".format(acc_sum / 10))
        log.write("@@@  Validation--accuracy:{}".format(acc_sum / 10))

        saver.save(sess, '{}/model_epoch_{}.ckpt'.format(model_path, n+1))