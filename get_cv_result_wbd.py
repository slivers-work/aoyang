import os.path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from aoyang_utils.read_img import read_img
from aoyang_utils.logfile import CONFIGCONSTANTPARAM
from aoyang_utils.read_cfg import CFGPARAM

from aoyang_method.methods.opencv.utils_cv.chip_utils import get_min_distance, get_min_distance_direction,judge_angle_byline
class CVRESULTWBD:
    def __init__(self, img_path,  info_dic):
        self.img_path = img_path
        self.img_name = os.path.basename(img_path)
        self.imgGray = read_img(img_path)
        self.thresh_ang = 3
        self.thresh_crowd = 0.5
        self.thresh_hollow = 0.9
        self.ng_hollow=False
        self.ng_noline=False
        self.ng_sanjing = []
        self.ng_ang=[]
        self.ng_crowd=[]
        self.ng_sanjing=[]
        self.ng_miss = []
        self.ng_canjing = []
        self.ng_secha = []
        self.rect_avg_x =  10
        self.rect_avg_y = 10
        self.average_distance_x = 15
        self.average_distance_y = 15
        self.chip_type = self.img_name.split('_')[1]
        self.chip_pianhao = self.img_name.split('_')[0]
        self.th2_src = self.imgGray.copy()
        self.contour_double_rect = []
        try:
            self.chip_num = int(self.img_name[:-4].split('_')[-1])
        except:
            self.chip_num = 160000
            pass



    def get_json(self):
        name_img = os.path.basename(self.img)
        # json_file = os.path.join(, )


    def get_chip(self):
        img_shape = self.imgGray.shape
        ret2, th2 = cv2.threshold(self.imgGray, CFGPARAM.wbd_pix_white, 255, cv2.THRESH_BINARY)
        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # RETR_EXTERNAL
        self.x_got, self.y_got, self.w_got, self.h_got = 100000,100000,0,0

        # for obj in contours:
        #     area_num = cv2.contourArea(obj)
        #     if area_num < img_shape[1]*img_shape[0]//30:
        #         continue
        #     x, y, w, h = cv2.boundingRect(obj)
        #     self.x_got = int(np.floor(x))
        #     self.y_got = int(np.floor(y))
        #     self.w_got = int(np.ceil(w))
        #     self.h_got = int(np.ceil(h))
        #
        #     self.imgchip = self.imgGray[self.y_got:self.y_got + self.h_got, self.x_got:self.x_got + self.w_got]
            # self.x_got, self.y_got, self.w_got, self.h_got = int(x), y, 0, 0

        for contour in contours:
            if cv2.contourArea(contour) < img_shape[1]*img_shape[0]//30:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            self.x_got = min(x, self.x_got)
            self.y_got = min(y, self.y_got)
            self.w_got = max(self.w_got, w)
            self.h_got = max(self.h_got, h)
        #
        if self.x_got ==100000:
            self.x_got = 0
            self.y_got = 0
            self.down = self.imgGray.shape[0]
            self.right = self.imgGray.shape[1]
        else:
            self.x_got = max(0, self.x_got - 50)
            self.y_got = max(0, self.y_got - 50)
            self.down = min(self.y_got+self.h_got+100, self.imgGray.shape[0])
            self.right = min(self.x_got+self.w_got+100, self.imgGray.shape[1])

        self.imgchip = self.imgGray[self.y_got:self.down, self.x_got:self.right]


    def get_th2img(self, kerner_numx = 3, kerner_numy= 3,):
        # ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # cv2.imwrite(r'D:\aoyang\code_my\self.th2.jpg', th2 )

        ret2, th2 = cv2.threshold(self.imgGray, CFGPARAM.wbd_pix_thread, 255, cv2.THRESH_BINARY)
        self.th2_src  = th2.copy()
        # kernel_square = np.ones((3, 3), np.uint8)
        kernel_square = cv2.getStructuringElement(cv2.MORPH_RECT, (kerner_numx, kerner_numy))
        th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel_square)
        self.th2 = th2
        # cv2.imwrite(r'D:\aoyang\code_my\self.th2.jpg', self.th2 )

        # # kernel_square = np.ones((3, 3), np.uint8)
        # ret2, th2 = cv2.threshold(self.imgGray, 230, 255, cv2.THRESH_BINARY)
        # # kernel_square = np.ones((3, 3), np.uint8)
        #
        # th21 = th2
        # cv2.imwrite(r'D:\aoyang\test_img\aa.jpg', th2)
        # ret2, th2 = cv2.threshold(self.imgGray, 30, 255, cv2.THRESH_BINARY_INV)
        # # kernel_square = np.ones((3, 3), np.uint8)
        # kernel_square = cv2.getStructuringElement(cv2.MORPH_RECT, (kerner_numx, kerner_numy))
        # th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel_square)
        # th2 = th2
        # cv2.imwrite(r'D:\aoyang\test_img\aa1.jpg', th2)
        # img_total = th2 + th21
        # kernel_square = cv2.getStructuringElement(cv2.MORPH_RECT, (kerner_numx, kerner_numy))
        # self.th2 = cv2.morphologyEx(img_total, cv2.MORPH_CLOSE, kernel_square)
        # cv2.imwrite(r'D:\aoyang\test_img\aa2.jpg', self.th2)


    # def get_sanjing(self):
    #     '''
    #     获取到芯粒区后；判断芯粒区之外的坐标
    #     :return:
    #     '''
    #     # ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    #     ret2, th2 = cv2.threshold(self.imgGray, 30, 255, cv2.THRESH_BINARY_INV)
    #
    #     contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
    #     img_zero_all = np.zeros(th2.shape, dtype=np.uint8)
    #     cv2.fillPoly(img_zero_all, contours, 255)
    #     kernel_square = np.ones((105, 105), np.uint8)
    #     img_zero_only = cv2.morphologyEx(img_zero_all, cv2.MORPH_CLOSE, kernel_square)
    #     contours, hier = cv2.findContours(img_zero_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
    #     big_contours = []
    #     for obj in contours:
    #         # area_num = cv2.contourArea(obj)
    #         rect = cv2.minAreaRect(obj)
    #         (x, y), (w, h), ang = rect
    #         area_numr = w * h
    #         if area_numr < self.rect_avg_x * self.rect_avg_y * 50:
    #             continue
    #         big_contours.append(obj)
    #     img_zero_only = np.zeros(th2.shape, dtype=np.uint8)
    #     cv2.fillPoly(img_zero_only, big_contours, 255)
    #
    #     got_black_img = self.img_zero_all - img_zero_only
    #     # cv2.imwrite(r'E:\aoyang\test_img\self.img_zero_all.jpg', self.img_zero_all)
    #     # cv2.imwrite(r'E:\aoyang\test_img\self.img_zero_only.jpg', img_zero_only)
    #
    #     # 检测散晶
    #     _, got_black_img = cv2.threshold(got_black_img, 200, 255, cv2.THRESH_BINARY)
    #     contours, hier = cv2.findContours(got_black_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
    #
    #     for obj in contours:
    #         area_num = cv2.contourArea(obj)
    #         rect = cv2.minAreaRect(obj)
    #         (x, y), (w, h), ang = rect
    #         area_numr = w * h
    #         # print(area_num, avg_area)
    #         if  self.rect_avg_x * self.rect_avg_y * 10<area_numr or  area_numr <  self.rect_avg_x * self.rect_avg_y * 0.4:
    #             continue
    #         if x < 10 or y < 10 or x + w > self.th2.shape[1] - 10 or y + h > self.th2.shape[0] - 10:
    #             continue
    #         if judge_value_ratio(self.imgGray, obj, self.thresh_sanjing):
    #             self.ng_sanjing.append((x, y))
    #
    #     # 检测残晶
    #     got_black_img = cv2.bitwise_and(self.img_zero_all, img_zero_only)
    #     # cv2.imwrite(r'E:\aoyang\test_img\self.img_zero_all.jpg', self.img_zero_all)
    #     # cv2.imwrite(r'E:\aoyang\test_img\self.img_zero_only.jpg', img_zero_only)
    #
    #     # _, got_black_img = cv2.threshold(got_black_img, 200, 255, cv2.THRESH_BINARY)
    #     # contours, hier = cv2.findContours(got_black_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
    #     #
    #     # for obj in contours:
    #     #     area_num = cv2.contourArea(obj)
    #     #     rect = cv2.minAreaRect(obj)
    #     #     (x, y), (w, h), ang = rect
    #     #     area_numr = w * h
    #     #     # print(area_num, avg_area)
    #     #     if area_numr < self.rect_avg_x * self.rect_avg_y * 0.8:
    #     #         continue
    #     #     if x < 10 or y < 10 or x + w > self.th2.shape[1] - 10 or y + h > self.th2.shape[0] - 10:
    #     #         continue
    #     #     self.ng_miss.append((x, y))
    #
    def get_contours(self):
        th2 = self.th2_src

        # # ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # ret2, th2 = cv2.threshold(self.imgGray, 30, 255, cv2.THRESH_BINARY_INV )
        # kernel_square =  np.ones((3, 3), np.uint8)
        # th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel_square)
        # self.th2 = th2

        contours, hier = cv2.findContours(th2, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL

        # 让添加
        self.img_zero_all = np.zeros(th2.shape, dtype=np.uint8)
        cv2.fillPoly(self.img_zero_all, contours, 255)
        # cv2.imwrite(r'D:\aoyang\code_my\img_zero_allimgchipa.jpg', self.img_zero_all)
        # self.img_zero_all = cv2.drawContours(self.img_zero_all , contours, -1, 255, -1)


        contour_list = []
        area_list = []
        ang_list = []

        contourArea_list = []


        max_area = 0
        for obj in contours:

            area_num_count = cv2.contourArea(obj)
            (x, y), (w, h), ang = cv2.minAreaRect(obj)
            area_num = w*h

            if area_num>max_area:
                max_area = area_num
            if area_num < CFGPARAM.wbd_area_min:
                continue
            if area_num > CFGPARAM.wbd_area_max or max(w,h)>200:
                continue
            contourArea_list.append(area_num_count)
            area_list.append(w * h)
            ang_list.append(abs(ang))

            contour_list.append(obj)
        area_list.sort()
        # ang_list.sort()
        contourArea_list.sort()


        # img_zero = np.zeros(self.th2.shape, dtype=np.uint8)
        # img_zero = cv2.drawContours(img_zero, contour_list, -1, 255, -1)
        # cv2.imwrite(r'D:\aoyang\code_my\contourArea_list.jpg', img_zero)


        area_list_len = len(area_list)//2
        diff_len = int(len(area_list)*0.1)
        avg_area = np.average(area_list[area_list_len-diff_len:area_list_len+diff_len])
        # CONFIGCONSTANT = CONFIGCONSTANTPARAM()
        # CONFIGCONSTANT.get_log()
        # CONFIGCONSTANT.write_log.info("矩形的面积的平均值："+self.img_name+"：{}".format(avg_area))

        area_list_len = len(contourArea_list)//2
        diff_len = int(len(contourArea_list)*0.1)
        self.avg_contourArea = np.average(contourArea_list[area_list_len-diff_len:area_list_len+diff_len])
        # CONFIGCONSTANT.write_log.info("矩形的contourArea面积的平均值："+self.img_name+"：{}".format(self.avg_contourArea))


        # area_list_len = len(ang_list)//2
        # diff_len = int(len(ang_list)*0.1)
        # self.avg_angle = np.average(ang_list[area_list_len-diff_len:area_list_len+diff_len])
        # CONFIGCONSTANT.write_log.info("矩形的角度的平均值："+self.img_name+"：{}".format(self.avg_angle))


        ret2, th2_b = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # cv2.imwrite(r'D:\aoyang\code_my\th2_b_sj.jpg', th2_b)
        contours_b, hier = cv2.findContours(th2_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        hull_list_sanjing = []
        for contour in contours_b:
            area_big = cv2.contourArea(contour)
            if max_area-100 < area_big or area_big < 1000 * self.avg_contourArea:
                continue

            hull_list_sanjing.append(cv2.convexHull(contour))

        # 二次确认后的数据
        self.contours_list = []
        rect_x = 0
        rect_y = 0
        # 提取矩形中心坐标
        self.centroids = []
        self.ng_ang = []
        # self.ng_miss = []# 缺失的情况
        for aa, obj in enumerate(contour_list):
            rect = cv2.minAreaRect(obj)
            (x, y), (w, h), ang = rect
            area_num = w*h

            is_in = False
            point = (x+w/2, y+h/2)
            for cv_hull in hull_list_sanjing:
                if cv2.pointPolygonTest(cv_hull, tuple(point), False) >= 0:
                    is_in = True
                    break
            if is_in:
                continue


            # 计算残晶的部分:
            # area_contour = cv2.contourArea(obj)

            if area_num < avg_area*0.7:
                continue
            if area_num > avg_area*150:
                continue


            self.contours_list.append(obj)

            if abs(ang) > 45:

                # ang = 90 - abs(ang)
                rect_x += rect[1][1]
                rect_y += rect[1][0]

                # w_img = int(h)
                # h_img = int(w)

            else:
                rect_x += rect[1][0]
                rect_y += rect[1][1]

                # w_img = int(w)
                # h_img = int(h)

            # # 进行角度检测：
            # if abs(ang-self.avg_angle)>self.thresh_ang:
            #     x = int(x)
            #     y = int(y)
            #     img_line = self.th2[y - 5:y + h_img + 5, x - 5:x + w_img + 5]
            #     # cv2.imwrite(r'D:\aoyang\code_my\aa\self.th2.jpg', self.th2)
            #
            #     max_temp = max(w_img, h_img)
            #     min_temp = min(w_img, h_img)
            #     if max_temp>39 and max_temp*1.0/min_temp > 6:
            #
            #         is_ang = judge_angle_byline(img_line, self.avg_angle+self.thresh_ang)
            #
            #         if is_ang:
            #             # cv2.imwrite(r'D:\aoyang\code_my\aa\{}.jpg'.format(aa), img_line)
            #             self.ng_ang.append([x, y])



        self.rect_avg_x = rect_x/(len(self.contours_list)+0.000001)
        self.rect_avg_y = rect_y/(len(self.contours_list)+0.000001)

        # CONFIGCONSTANT.write_log.info("矩形的宽和高的平均值："+self.img_name+"宽：{}， 高：{}".format(self.rect_avg_x, self.rect_avg_y))
        img_zero = np.zeros(th2.shape, dtype=np.uint8)
        cv2.fillPoly(img_zero, self.contours_list, 255)

        # img_zero = cv2.drawContours(img_zero, self.contours_list, -1, 255, -1)
        # cv2.imwrite(r'D:\aoyang\code_my\thsrca.jpg', img_zero)

        try:
            diff_x =max(8, self.rect_avg_x)
            diff_y = max(8, self.rect_avg_y)
        except:

            diff_x =18
            diff_y = 18
        dis_x_direction = int(diff_x)*2+3
        dis_y_direction = int(diff_y)*2+3

        kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (dis_x_direction+50, dis_y_direction+50))
        img_zero_big1 = cv2.dilate(img_zero, kernel_rect, iterations=1)
        # cv2.imwrite(r'D:\aoyang\code_my\img_zero_big1a.jpg', img_zero_big1)
        contours_b, hier = cv2.findContours(img_zero_big1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        img_shape = img_zero_big1.shape

        for contour in contours_b:
            box_rect = cv2.boundingRect(contour)
            if box_rect[0]<50 or box_rect[1]<50 or box_rect[0]+box_rect[2]>img_shape[1]-50 or box_rect[1]+box_rect[3]>img_shape[0]-50:
                # print('a', cv2.contourArea(contour))
                continue
            # print("box_rect[2]*box_rect[3]", box_rect[2]*box_rect[3])
            if CFGPARAM.wbd_sj_min<box_rect[2]*box_rect[3]<CFGPARAM.wbd_sj_max:
                box_rect = [int(x) for x in box_rect]
                img_src_small = self.th2_src[box_rect[1]:box_rect[1]+box_rect[3], box_rect[0]:box_rect[0]+box_rect[2]]
                img_gray_small = self.imgGray[box_rect[1]:box_rect[1]+box_rect[3], box_rect[0]:box_rect[0]+box_rect[2]]

                kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                img_src_small = cv2.dilate(img_src_small, kernel_rect, iterations=1)
                # 1. 计算白色点的个数
                # 找出像素值大于200的点
                points = np.where(img_gray_small > 230)

                # 计算点的个数
                count_big200 = len(points[0])
                # 2. 计算minrect，计算点的数量
                contours, _  = cv2.findContours(img_src_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                big_contour_rect = 0
                # big_rect = None
                for con in contours:
                    re_temp = cv2.minAreaRect(con)
                    re_area = re_temp[1][0]*re_temp[1][1]
                    if re_area > big_contour_rect:
                        big_contour_rect = re_area
                        # big_rect = re_temp
                # 3. 判断两个值的比值情况：
                # print("count_big200*1.0/big_contour_rect", count_big200*1.0/big_contour_rect)# 1.62

                if count_big200*1.0/big_contour_rect > 0.45:

                    # box = cv2.boxPoints(big_rect).astype(np.int32)

                    # 绘制旋转矩形
                    # cv2.drawContours(img_src_small, [box], 0, 127, 2)

                    # 绘制轮廓和最小外接矩形


                    # cv2.imwrite(r'D:\aoyang\code_my\img_src_small.jpg', img_src_small)

                    self.ng_sanjing.append((int(box_rect[0]),int(box_rect[1])))


        #


        '''
        2024-10-20 17:01:59,479 [INFO] merge_methods.78 root:	yolo 检测：HALM241015035411AA020_BPB0J44N_12699.JPG：defaultdict(<class 'list'>, {'plbq': [[1841, 1055]], 'jjby': [[281, 2014], [913, 1991]]})
        '''


    # def get_angle(self):
if __name__ == '__main_a_':
    img_path = r'E:\BaiduNetdiskDownload\oyang\pailieyichang_chip\2_HAF3240819082238YA032_BHM0M33A_7744.JPG'
    img_path = r'E:\chip_detect\test_image\HAE7240918025557BA027_BPB0J49C_10889.JPG'
    img_path = r'D:\yi\wbd\HAG3240829055039AA091_GPB0H13H_33801.JPG'

    # img_content = cv2.imread(img_path)
    # 调用函数
    cv_method = CVRESULTWBD(img_path, {})
    cv_method.get_chip()
    cv_method.get_contours()
    # cv_method.get_space()
    # cv_method.get_hollow()
    # print(cv_method.ng_hollow)
    # print(cv_method.ng_noline)
    # print(cv_method.ng_ang)
    print(cv_method.ng_sanjing)
import time
if __name__ == '__main__':

    src_path = r'D:\result\114_wrong\jjyc_dst'
    src_path = r'C:\Users\AMT-ZHXL\Desktop\dia\secha'
    src_path = r'C:\Users\AMT-ZHXL\Desktop\sanjing1027'
    # img_content = cv2.imread(img_path)
    # 调用函数c
    img_path = r'C:\Users\AMT-ZHXL\Desktop\ceshi1027\HAEB241026141625BA029_BPB0V37E_6899.JPG'
    src_path = r'C:\Users\AMT-ZHXL\Desktop\yuanpiansanlijing'
    src_path = r'C:\Users\AMT-ZHXL\Desktop\dia\wbd'
    dst_path = src_path+'dst'
    if not os.path.isdir(dst_path):
        os.mkdir(dst_path)
    starttiem = time.time()
    info_dic = {

    }

    imglist = os.listdir(src_path)
    for img_name in imglist:
        starttiem = time.time()
        print(img_name)
        # self.thresh_crowd = info_dic['间距异常'][0]
        # self.thresh_hollow = min(1 - info_dic['空洞占比'] + 0.1, 0.93)
        info_dic['歪斜']=[2,0]
        info_dic['间距异常']=[0.5,0]
        info_dic['空洞占比'] =90* 0.01
        if not img_name.endswith('.JPG'):
            continue
        img_path = os.path.join(src_path, img_name)
        cv_method = CVRESULTWBD(img_path, info_dic)
        cv_method.get_th2img(3)
        cv_method.get_contours()
        print(cv_method.ng_sanjing)

        if len(cv_method.ng_sanjing):
            cv2.imwrite(os.path.join(dst_path, img_name), cv_method.imgGray)
        print(time.time()-starttiem)