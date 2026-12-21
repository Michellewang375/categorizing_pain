import cv2
import os
import numpy as np
import pandas as pd
import sys
np.set_printoptions(threshold = sys.maxsize)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
import csv
def get_imlist(path):
    return [os.path.join(path,f) for f in os.listdir(path) if f.endswith('.png')]
   # 图像个数
# 遍历每张图片
#新的数据集命名为了fer2020,分别打开每个数据集进行编写，首先training部分:

with open("very_severe.csv", 'w',newline='') as f:
    f.write('emotion,pixel,Usage\n')
    c = get_imlist(r"/Users/michellewang/Desktop/very_severe")
    d = len(c)
    for i in range(d):
        img = cv2.imread(c[i],cv2.IMREAD_GRAYSCALE)  # 打开图像
        img_ndarray = np.asarray(img)  # 将图像转化为数组并将像素转化到0-1之间
        data = cv2.resize(img_ndarray,(48,48))#图像大小48*48像素值
        data = data.reshape(-1)
        s = data.shape
        csv_writer = csv.writer(f)
        pixels = (" ".join(str(s) for s in data))
        csv_writer.writerow(['4',pixels,"Training"])