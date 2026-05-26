import os
from multiprocessing import Pool
os.chdir(r'D:\aoyang\aoyang_method\methods\yolo')
print("New working directory:", os.getcwd())

from .invoke_v5 import detect_chip

from code_yolo.cut_img import get_cut_img
import cv2
import numpy as np
from collections import defaultdict
# 主函数，用于处理单个图片的检测
from aoyang_utils.read_cfg import CFGPARAM

def judge_angle_byline(gray, thresh_ang_big=10, thresh_ang_small=5):

    gray_s = cv2.merge([gray,gray,gray])
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    # 使用概率霍夫线变换
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 15, minLineLength=20, maxLineGap=1)
    is_big = False
    is_small = False
    ang_list = []
    if lines is not None:
        # 绘制所有检测到的直线
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dif_y = abs(y2-y1)
            dif_x = abs(x2-x1)
            # if dif_y<=1:
            #     dif_y=0
            # if dif_x<=1:
            #     dif_x=0
            angle_rad = np.arctan2(dif_y, dif_x)
            angle_deg = np.degrees(angle_rad)
            if angle_deg > 45:
                angle_deg = 90 - angle_deg
            ang_list.append(abs(angle_deg))
            ang_list.append(abs(angle_deg))

            cv2.line(gray_s, (x1, y1), (x2, y2), (0, 0, 255), 2)
    # print("ang_list", ang_list)
    if len(ang_list) and  max(ang_list)>thresh_ang_big :
        is_big = True
        is_small = True
    elif len(ang_list) and  max(ang_list)>thresh_ang_small :
        is_big =  False
        is_small = True


    return is_big, is_small
def judge_angle(img_line, info_dic, chip_type = None,big_ang = 10, small_ang=5):
    if chip_type =='BPB0I27U':
        return True, True
    is_ang_big, is_ang_small = False, False
    h_img, w_img = img_line.shape[:2]
    ratio_wh = 1.4+(big_ang-10)*1.0/90
    if (h_img > info_dic[1] * ratio_wh or w_img > info_dic[0] * ratio_wh) and min(h_img,w_img)>20:
        is_ang_big = True
        is_ang_small = False
        return is_ang_big, is_ang_small

    max_temp = max(w_img, h_img)
    min_temp = min(w_img, h_img)
    if max_temp>39 and max_temp*1.0/min_temp > 5:

        is_ang_big, is_ang_small = judge_angle_byline(img_line)
        return is_ang_big, is_ang_small

    elif min(h_img,w_img)>20:
        #计算矩形的区域
        ret2, th2 = cv2.threshold(img_line, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        ang_got = 0
        for contour in contours:
            temp_rect = cv2.minAreaRect(contour)
            if temp_rect[1][1]*temp_rect[1][0]>h_img*w_img*0.7:
                ang_got_temp = temp_rect[-1]
                if abs(ang_got_temp)>45:
                    ang_got_temp = 90-abs(ang_got_temp)
                if ang_got_temp > ang_got:
                    ang_got = ang_got_temp

        # print("ang_got-rect:",img)
        if ang_got>big_ang:
            is_ang_big = True
            is_ang_small = True
        elif ang_got>small_ang:
            is_ang_big = False
            is_ang_small = True
        elif ang_got==0 and (h_img>info_dic[1]*1.2 or w_img>info_dic[0]*1.2):
            is_ang_big = True
            is_ang_small = False
        return is_ang_big, is_ang_small
    else:
        ret2, th2 = cv2.threshold(img_line, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        ang_got = 0
        for contour in contours:
            temp_rect = cv2.minAreaRect(contour)
            if temp_rect[1][1]*temp_rect[1][0]>h_img*w_img*0.7:
                ang_got_temp = temp_rect[-1]
                if abs(ang_got_temp)>45:
                    ang_got_temp = 90-abs(ang_got_temp)
                if ang_got_temp > ang_got:
                    ang_got = ang_got_temp
        if ang_got>20:
            is_ang_big = True
            is_ang_small = True
        elif ang_got>10 :
            is_ang_big = False
            is_ang_small = True
        else:
            is_ang_big = False
            is_ang_small = False
        return is_ang_big, is_ang_small









number_lj = 0
def yolo_detect( i, cut_img,  point_dic, info_dic , chip_type =None,  cv_method = None):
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
        # print(detect_result)
        if len(detect_result) > 0:

            # dispath = r'D:\result\yolo'

            for rect_dict in detect_result:



                # print(rect_dict)
                box = rect_dict['position']
                class_box = rect_dict['class']



                if class_box == 'jjby' and rect_dict['conf']<CFGPARAM.yolo_jjby:
                    continue
                if class_box == 'plbq' and rect_dict['conf']<CFGPARAM.yolo_plbq:
                    continue
                if class_box == 'malposition' and rect_dict['conf']<CFGPARAM.yolo_malposition:
                    continue

                if class_box == 'sc' and rect_dict['conf']<CFGPARAM.yolo_sc:
                    continue


                if class_box == 'lj' and rect_dict['conf']<CFGPARAM.yolo_lj:
                    continue

                if class_box == 'sj' and rect_dict['conf']<CFGPARAM.yolo_sj:
                    continue



                box = [int(x) for x in box]
                x, y, w, h = box
                # left = int(x)+3
                # high = int(y)+3
                # right = int(x + w)-6
                # low = int(y + h)-6
                left = max(0, int(x)-1)
                high = max(int(y)-1,0 )
                right = min(int(x + w)+2, cutimg_shape[1])
                low = min(int(y + h)+2, cutimg_shape[0])

                left_a = int(x)
                high_a = int(y)
                right_a = int(x + w)
                low_a = int(y + h)

                # 四周的进行排除
                diff_thre = 10
                if left<diff_thre or high <diff_thre or right>cutimg_shape[1]-diff_thre or low>cutimg_shape[0]-diff_thre:
                    continue

                if class_box == 'jjby':
                    if w*h<2*info_dic[0]*info_dic[1]:
                        continue
                    try:
                        if w>info_dic[0]*1.7 and h<info_dic[1]*1.5:
                            if cv_method.average_distance_x -info_dic[0]<10:
                                continue
                        elif h > info_dic[1] * 1.7 and w < info_dic[0] * 1.5:
                            if cv_method.average_distance_y - info_dic[1] < 10:
                                continue
                    except:
                        pass

                if class_box =='plbq':
                    # print('5'*100)
                    small_img = cut_img[high:low, left:right]
                    # cv2.imwrite(r'D:\result\chip\a\b\a.jpg', small_img)
                    # input()

                    is_ang_big, is_ang_small = judge_angle(small_img, info_dic, chip_type,CFGPARAM.yolo_angle_big, CFGPARAM.yolo_angle_small)
                    point_list = [[[left, high]], [[left, low]], [[right, low]], [[right, high]]]
                    results_dic[class_box].append([left + points[0], high + points[1], is_ang_big, is_ang_small])
                    continue
                if class_box =='sc':
                    results_dic['canjinga'].append([left + points[0], high + points[1]])

                    small_img = cut_img[high:low, left:right]
                    # 计算像素值小于30的点的个数
                    # 计算像素值大于30小于78的点的个数
                    # 两者个数比例超过
                    if not small_img.dtype.kind in 'bif':
                        small_imga = small_img.astype(np.float64)
                    count_small = np.sum((small_imga > -1) & (small_img < 30.5))
                    count_smaller = np.sum((small_imga > 30.5) & (small_img < 78.5))

                    if count_smaller*1.0/(count_small+0.0001)> CFGPARAM.yolo_sc_area:
                        # print("count_smaller*1.0/count_small",count_smaller*1.0/count_small)
                        results_dic[class_box].append([left + points[0], high + points[1]])
                    else:
                        continue
                if class_box == 'double' or class_box == 'double2':
                    # print(box)
                    # print(info_dic)
                    area_d = box[2]*box[3]
                    if area_d< info_dic[0]*info_dic[1]*CFGPARAM.yolo_double:
                        continue
                    small_img = cut_img[high:low, left:right]
                    ret2, th2 = cv2.threshold(small_img, 30, 255, cv2.THRESH_BINARY_INV)
                    # 设置膨胀操作的核
                    kernel = np.ones((5, 5), np.uint8)
                    # 进行膨胀操作
                    dilated_image = cv2.dilate(th2, kernel, iterations=1)
                    # 寻找轮廓
                    contours, _ = cv2.findContours(dilated_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    # 存储最小外接矩形面积的列表
                    areas = []
                    for contour in contours:
                        rect = cv2.minAreaRect(contour)
                        box = cv2.boxPoints(rect)
                        # box = np.int0(box)
                        # box = np.int0(box)
                        area = rect[1][0] * rect[1][1]
                        areas.append(area)

                    if areas:
                        max_area_index = np.argmax(areas)
                        max_area = max(areas)#areas[max_area_index]
                        if max_area < info_dic[0] * info_dic[1] * CFGPARAM.yolo_double:
                            continue

                point_list = [[[left, high]], [[left, low]], [[right, low]], [[right, high]]]
                results_dic[class_box].append([left+points[0], high+points[1]])

    return results_dic




# 主函数入口点
def maian():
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
        results = pool.map(yolo_detect, image_paths)

    # # 处理检测结果
    # for result in results:
    #     # 处理每个检测结果
    #     pass

def one():
    # 获取待检测图片的文件夹路径
    images_folder = r'E:\BaiduNetdiskDownload\oyang\pailieyichang'

    # 获取文件夹中所有图片的路径
    image_paths = r"C:\Users\AMT-ZHXL\Desktop\dia\1115\HAA7241114154049CA035_BPB0X43I_4397.JPG"
    image_paths = r'C:\Users\AMT-ZHXL\Desktop\dia\new1129\HAH9250307094049AA075_BPB1B42F_5097.JPG'
    imgchip = cv2.imread(image_paths,0)
    cut_imgs, point_dic = get_cut_img(imgchip, cov_thre=200)

    for i, cut_img in enumerate(cut_imgs):
        print(i)
        yolo_detect(i, cut_img, point_dic=point_dic ,info_dic=None)
import  time

if __name__ == "__main__":
    s = time.time()
    one()
    # main()
    print('aa:', time.time()-s)