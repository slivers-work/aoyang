import os
from multiprocessing import Pool
# os.chdir(r'D:\aoyang\aoyang_method\methods\yolo')
# print("New working directory:", os.getcwd())

from invoke_v5_qk import detect_chip
from collections import Counter
from code_yolo.cut_img import get_cut_img
import cv2
import numpy as np
from collections import defaultdict
# 主函数，用于处理单个图片的检测

number_lj = 0

def judge_location(img_shape, box):
    box = [int(x) for x in box]
    x, y, w, h = box
    left = int(x)
    up = int(y)
    right = int(x + w)
    down = int(y + h)

    orientation = None

    left_thresh = left*1.0/img_shape[1]
    up_thresh = up*1.0/img_shape[0]
    right_thresh = (img_shape[1]-right)*1.0/img_shape[1]
    down_thresh = (img_shape[0]-down)*1.0/img_shape[1]


    if left_thresh < right_thresh and left_thresh<0.3:
        orientation = 'left'
    elif left_thresh > right_thresh and right_thresh<0.3:
        orientation = 'right'
    elif up_thresh > down_thresh and down_thresh<0.3:
        orientation = 'down'
    elif up_thresh < down_thresh and up_thresh<0.3:
        orientation = 'up'
    return orientation


def most_frequent(lst):
    c = Counter(lst).most_common(1)
    return c[0][0]

def yolo_detect_qk(cut_img):
    '''

    :param i: 第i张裁剪图
    :param cut_img: 裁剪的图像
    :param cutimgs_zero_dic:
    :param results_dic: 记录错误的坐标
    :param point_dic: 记录id裁剪图对应的坐标点
    :param info_dic: opencv二次校验的信息
    :return:
    '''

    orientation = None
    if True:
        cutimg_shape = cut_img.shape

        if cutimg_shape[-1]!=3:
            # # TODO 放入yolo进行检测
            cut_img_BGR = cv2.merge([cut_img, cut_img, cut_img])
        else:
            cut_img_BGR = cut_img
            #
            # # yolo 检测结果
        detect_result = detect_chip(cut_img_BGR)


        orientation_qk = None
        orientation_t = []
        orientation_jia = None

        if len(detect_result) > 0:

            for rect_dict in detect_result:
                # print(rect_dict)
                box = rect_dict['position']
                class_box = rect_dict['class']


                if class_box == 'qk' or class_box=='qk2':

                    orientation_qk = judge_location(cutimg_shape, box)
                elif class_box=='t':
                    orientation_t.append(judge_location(cutimg_shape, box))
                elif class_box == 'jia':
                    orientation_jia=judge_location(cutimg_shape, box)

            if orientation_qk is not None:
                orientation = orientation_qk
            elif orientation_jia is not None:
                orientation = orientation_jia
            elif len(orientation_t):
                orientation = most_frequent(orientation_t)

    return orientation

# 主函数入口点
def main():
    # 设置YOLO模型路径和检测阈值等参数
    # model_path = r'E:\zjc\yolov5-master\weights\yolov5s.pt'
    # confidence_threshold = 0.5

    # 获取待检测图片的文件夹路径
    images_folder = r'D:\result\chip'

    # 获取文件夹中所有图片的路径
    image_paths = [os.path.join(images_folder, f) for f in os.listdir(images_folder) if
                   os.path.isfile(os.path.join(images_folder, f))]

    for img in image_paths:
        print(img)
        img = cv2.imread(img)
        ora = yolo_detect(img)
        print(ora)

    # 创建进程池
    # with Pool(processes=3) as pool:
    #     # 使用map并行处理图片列表
    #     results = pool.map(yolo_detect, image_paths)

    # # 处理检测结果
    # for result in results:
    #     # 处理每个检测结果
    #     pass

import  time

if __name__ == "__main__":
    s = time.time()
    main()
    print('aa:', time.time()-s)