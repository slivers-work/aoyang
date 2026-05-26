import os
from multiprocessing import Pool
# from yolov5 import YOLOv5  # 假设您已经安装了YOLOv5
os.chdir(r'D:\aoyang\aoyang_method\methods\yolo')
from invoke_v5_wbd import detect_chip

from code_yolo.cut_img import get_cut_img
import cv2
import numpy as np
from collections import defaultdict
from aoyang_utils.read_cfg import CFGPARAM

# 主函数，用于处理单个图片的检测
def yolo_detect_wbd( i, cut_img,  point_dic, info_dic ):
    '''

    :param i: 第i张裁剪图
    :param cut_img: 裁剪的图像
    :param cutimgs_zero_dic:
    :param results_dic: 记录错误的坐标
    :param point_dic: 记录id裁剪图对应的坐标点
    :param info_dic: opencv二次校验的信息
    :return:
    '''
    results_dic = defaultdict(list)

    points = point_dic[i]

    if True:
        cutimg_shape = cut_img.shape
        # # TODO 放入yolo进行检测
        cut_img_BGR = cv2.merge([cut_img, cut_img, cut_img])
        #
        # # yolo 检测结果
        detect_result = detect_chip(cut_img_BGR)

        if len(detect_result) > 0:

            for rect_dict in detect_result:
                # print(rect_dict)
                box = rect_dict['position']
                class_box = rect_dict['class']
                if class_box =='fm' or class_box=='sj':
                    continue
                if class_box == 'lj' and rect_dict['conf']<CFGPARAM.wbd_yolo_lj:
                    continue

                box = [int(x) for x in box]
                x, y, w, h = box
                left = int(x)+3
                high = int(y)+3
                right = int(x + w)-6
                low = int(y + h)-6


                left_a = int(x)
                high_a = int(y)
                right_a = int(x + w)
                low_a = int(y + h)
                small_img = cut_img[high_a:low_a, left_a:right_a]

                # 四周的进行排除
                if left<50 or high < 50 or right>cutimg_shape[1]-50 or low>cutimg_shape[0]-50:
                    continue

                point_list = [[[left, high]], [[left, low]], [[right, low]], [[right, high]]]
                results_dic[class_box].append([left+points[0], high+points[1]])

    return results_dic




# 主函数入口点
def main():
    # 设置YOLO模型路径和检测阈值等参数
    model_path = r'E:\zjc\yolov5-master\weights\yolov5s.pt'
    confidence_threshold = 0.5

    # 获取待检测图片的文件夹路径
    images_folder = r'E:\BaiduNetdiskDownload\oyang\pailieyichang'

    # 获取文件夹中所有图片的路径
    image_paths = [os.path.join(images_folder, f) for f in os.listdir(images_folder) if
                   os.path.isfile(os.path.join(images_folder, f))]

    # 创建进程池
    with Pool(processes=3) as pool:
        # 使用map并行处理图片列表
        results = pool.map(detect_image, image_paths)

    # # 处理检测结果
    # for result in results:
    #     # 处理每个检测结果
    #     pass

import  time

if __name__ == "__main__":
    s = time.time()
    main()
    print('aa:', time.time()-s)