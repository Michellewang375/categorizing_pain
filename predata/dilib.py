# import cv2
# import dlib
# from time import time
# import matplotlib.pyplot as plt
# hog_face_detector = dlib.get_frontal_face_detector()
# def hogDetectFaces(image, hog_face_detector, display = True):
#     height, width = image.shape
#     output_image = image.copy()
#     imgRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#     start = time()
#     results = hog_face_detector(imgRGB, 0)
#     end = time()
#     for bbox in results:
#         x1 = bbox.left()
#         y1 = bbox.top()
#         x2 = bbox.right()
#         y2 = bbox.bottom()
#         cv2.rectangle(output_image, pt1=(x1, y1), pt2=(x2, y2), color=(0, 255, 0), thickness=width // 200)
#     if display:
#         cv2.putText(output_image, text='Time taken: ' + str(round(end - start, 2)) + ' Seconds.', org=(10, 65),
#                     fontFace=cv2.FONT_HERSHEY_COMPLEX, fontScale=width // 700, color=(0, 0, 255),
#                     thickness=width // 500)
#         plt.figure(figsize=[15, 15])
#         plt.subplot(121);
#         plt.imshow(image[:, :, ::-1]);
#         plt.title("Original Image");
#         plt.axis('off');
#         plt.subplot(122);
#         plt.imshow(output_image[:, :, ::-1]);
#         plt.title("Output");
#         plt.axis('off');
#     else:
#         return output_image, results
# path = r'/Users/michellewang/Desktop/t1/VGG/data/Training/0/38.jpg'
# image = cv2.imread(path, 0)
# cv2.imshow(hogDetectFaces(image, hog_face_detector, display=True))






import dlib

img = dlib.load_rgb_image("/Users/michellewang/Desktop/t1/VGG/data/Training/7/15.jpg")
win = dlib.image_window(img)

detector = dlib.get_frontal_face_detector()
face = detector(img)

win.add_overlay(face)

win.wait_until_closed()





import cv2
import os

# printing out all paths in a file
d = "/Users/michellewang/Desktop/trial"
emp = []
for path in os.listdir(d):
    full_path = os.path.join(d, path)
    if os.path.isfile(full_path):
        # print(full_path)
        emp.append(full_path)


   # 读入图像
    for i in range(len(emp)):
        img = cv2.imread(emp[i])
             # 读入 ,放在同目录

            # 检测图像中的人脸
        face = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')  # 创建人脸检测器    放在同目录
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 将img转为回复图像，存放中gray中
        faces = face.detectMultiScale(gray, 1.1, 3)  # 检测图像中的人脸
            # print(faces)
        mytup = ()
        if faces == mytup:
            os.remove(full_path)
            emp.remove(emp[i])

left = len(emp)


print(left)
# print(abs(tot - left))
#
# for (x, y, w, h) in faces:  # 标注人脸区域
#     cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 4)

# cv2.imshow('result', img)  # 显示
# cv2.waitKey(0)  # 按任意键退出
# cv2.destroyAllWindows()  # 关闭所有窗口