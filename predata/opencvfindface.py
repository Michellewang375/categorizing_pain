# # human_face.py
# import cv2
#
# # 读入图像
# img = cv2.imread('4.jpg')  # 读入 ,放在同目录
#
# # 检测图像中的人脸
# face = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')  # 创建人脸检测器    放在同目录
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)# 将img转为回复图像，存放中gray中
# faces = face.detectMultiScale(gray, 1.1, 3)  # 检测图像中的人脸
# print(faces)
# for (x, y, w, h) in faces:  # 标注人脸区域
#     cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 4)
#
# cv2.imshow('result', img)  # 显示
# cv2.waitKey(0)  # 按任意键退出
# cv2.destroyAllWindows()  # 关闭所有窗口




import cv2
import os

def judge(emp):
    for i in range(len(emp)):
        img = cv2.imread(emp[i])
        face = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')  # 创建人脸检测器    放在同目录
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)# 将img转为回复图像，存放中gray中
        faces = face.detectMultiScale(gray, 1.1, 3)  # 检测图像中的人脸
        # print(type(faces))
        mytup = ()
        if faces == mytup:
            os.remove(emp[i])# 从文件删掉

if __name__ == '__main__':
    d = "/Users/michellewang/Desktop/trial"
    a = len(os.listdir(d))
    emp = []
    for path in os.listdir(d):
        full_path = os.path.join(d, path)
        if os.path.isfile(full_path):
            #print("fp_______________________")
            print(full_path)
            emp.append(full_path)
            #print(("emp:______________________"))
            print(emp)

    judge(emp)

