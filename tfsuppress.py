import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  
warnings.filterwarnings("ignore")

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
