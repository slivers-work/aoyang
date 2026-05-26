import os.path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from aoyang_utils.read_img import read_img
from aoyang_utils.logfile import CONFIGCONSTANTPARAM
from aoyang_method.methods.opencv.utils_cv.chip_utils import get_min_distance, get_min_distance_direction,\
    judge_angle_byline,judge_value_ratio,judge_canjing,judge_secha, cal_lanmo_val

from aoyang_utils.read_cfg import CFGPARAM

class CVRESULT:
    def __init__(self, img_path, total_name,  info_dic):
        self.img_path = total_name
        self.imgGray = read_img(img_path)

        self.img_name = os.path.basename(self.img_path)
        try:
            self.chip_type = self.img_name.split('_')[1]
            self.chip_pianhao = self.img_name.split('_')[0]
        except:
            pass
        self.imgchip = None
        try:
            self.chip_num = int(self.img_name[:-4].split('_')[-1])
        except:

            self.chip_num=5000
        self.imgGray = self.imgGray#[500:-1000, 500:-1000]

        img_shape = self.imgGray.shape
        if len(img_shape)==3:
            self.imgGray = cv2.cvtColor(self.imgGray, cv2.COLOR_BGR2GRAY)

        self.thresh_ang =0# info_dic['晶粒歪斜'][0]
        self.thresh_crowd = CFGPARAM.cv_crowd #info_dic['间距异常'][0]
        self.thresh_hollow = 1-CFGPARAM.cv_hollow#min(1 - info_dic['空洞占比']+0.1, 0.93)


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

        self.ng_hollow=False
        self.ng_noline=False
        self.ng_ang=[]
        self.ng_crowd=[]
        self.ng_sanjing=[]
        self.ng_miss = []
        self.ng_secha = []
        self.ng_canjing = []
        self.thresh_sanjing, self.thresh_sechano, self.thresh_secha = cal_lanmo_val(self.imgGray)

        self.contour_double_rect = []

    # def get_json(self):
    #     name_img = os.path.basename(self.img)
        # json_file = os.path.join(, )


    def get_th2img(self, kerner_numx = 3, kerner_numy= 3,):
        # if self.chip_type[:-1] == 'BDC0J18' or self.chip_type[:-1] == 'BDW0J19':
        #     ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        #     self.th2 = th2
        #     # cv2.imwrite(r'D:\aoyang\code_my\self.th2.jpg', th2)
        #     return
        # # cv2.imwrite(r'D:\aoyang\code_my\self.th2.jpg', th2 )
        # elif "BFB0N32G" in self.chip_type[:-1] or "BPB0J44N" in self.chip_type or self.chip_type =='BWP0H21A'  or 'BFP0G20A' in self.chip_type:
        #     ret2, th2 = cv2.threshold(self.imgGray, 55, 255, cv2.THRESH_BINARY_INV)
        #     # kernel_square = np.ones((3, 3), np.uint8)
        #     kernel_square = cv2.getStructuringElement(cv2.MORPH_RECT, (kerner_numx, kerner_numy))
        #     th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel_square)
        #     self.th2 = th2
        #
        #     # cv2.imwrite(r'D:\aoyang\code_my\self.th2.jpg', th2)
        #
        #     return
        # elif "BPB0H36B" in self.chip_type :
        #     ret2, th2 = cv2.threshold(self.imgGray, 45, 255, cv2.THRESH_BINARY_INV)
        #     # kernel_square = np.ones((3, 3), np.uint8)
        #     kernel_square = cv2.getStructuringElement(cv2.MORPH_RECT, (kerner_numx, kerner_numy))
        #     th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel_square)
        #     self.th2 = th2
        #
        #     # cv2.imwrite(r'D:\aoyang\code_my\self.th2.jpg', th2)
        #
        #     return
        # ret2, th2 = cv2.threshold(self.imgGray, CFGPARAM.cv_pix_thread, 255, cv2.THRESH_BINARY_INV)
        ret2, th2 = cv2.threshold(self.imgGray, 100, 255, cv2.THRESH_BINARY_INV)
        # kernel_square = np.ones((3, 3), np.uint8)
        kernel_square = cv2.getStructuringElement(cv2.MORPH_RECT, (kerner_numx, kerner_numy))
        th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel_square)
        self.th2 = th2

        # cv2.imwrite(r'D:\aoyang\code_my\self.th2a.jpg', th2)


    def get_sanjing(self):
        '''
        获取到芯粒区后；判断芯粒区之外的坐标
        :return:
        '''


        # ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ret2, th2 = cv2.threshold(self.imgGray, 40, 255, cv2.THRESH_BINARY_INV)

        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        img_zero_all = np.zeros(th2.shape, dtype=np.uint8)
        cv2.fillPoly(img_zero_all, contours, 255)
        # got_biger = int(max(self.rect_avg_y, self.rect_avg_x)+55)
        # if max(self.rect_avg_x, self.rect_avg_y)>min(self.rect_avg_y, self.rect_avg_x)*1.4:
        #     got_biger = int(max(self.rect_avg_y, self.rect_avg_x, self.average_distance_y, self.average_distance_x)*1.3)
        # else:
        #     got_biger = int(max(self.rect_avg_y, self.rect_avg_x, self.average_distance_y, self.average_distance_x) + 15)
        # print(got_biger)
        if max(self.rect_avg_x, self.rect_avg_y)>min(self.rect_avg_y, self.rect_avg_x)*1.4:
            got_biger_y = int(np.ceil(max(self.rect_avg_y,self.average_distance_y)*1.3))
            got_biger_x = int(np.ceil(max( self.rect_avg_x, self.average_distance_x)*1.3))
            # got_biger = int(np.ceil(max( self.rect_avg_x, self.average_distance_x,self.rect_avg_y,self.average_distance_y)*1.3))
        else:
            got_biger_x = int(np.ceil(max( self.rect_avg_x, self.average_distance_x) + 6))
            got_biger_y = int(np.ceil(max(self.rect_avg_y,  self.average_distance_y) + 6))

        # kernel_square = np.ones((got_biger, got_biger), np.uint8)
        # img_zero_only = cv2.morphologyEx(img_zero_all, cv2.MORPH_CLOSE, kernel_square)
        # kernel_square = np.ones((got_biger_x, got_biger_y), np.uint8)
        kernel_square = np.ones((int(self.average_distance_x), int(self.average_distance_y)), np.uint8)

        ts_a = (self.average_distance_x-self.rect_avg_x)/2+self.rect_avg_x/2+1
        ts_b = (self.average_distance_y-self.rect_avg_y)/2+self.rect_avg_y/2
        kernel_square = np.ones((int(ts_a), int(ts_b)), np.uint8)
        # kernel_square = np.ones((int(ts_b), int(ts_a)), np.uint8)
        # kernel_square = np.ones((got_biger, got_biger), np.uint8)
        # img_zero_only = cv2.morphologyEx(img_zero_all, cv2.MORPH_CLOSE, kernel_square)
        img_zero_only = cv2.dilate(img_zero_all, kernel_square, iterations=1)
        # img_zero_only = cv2.morphologyEx(img_zero_all, cv2.MORPH_CLOSE, kernel_square)
        contours, hier = cv2.findContours(img_zero_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        big_contours = []
        for obj in contours:
            # area_num = cv2.contourArea(obj)
            rect = cv2.minAreaRect(obj)
            (x, y), (w, h), ang = rect
            area_numr = w * h
            if area_numr < self.rect_avg_x * self.rect_avg_y * 50:
                continue
            big_contours.append(obj)
        img_zero_only = np.zeros(th2.shape, dtype=np.uint8)
        cv2.fillPoly(img_zero_only, big_contours, 255)

        got_black_img = self.img_zero_all - img_zero_only
        got_black_img = cv2.dilate(got_black_img, kernel_square, iterations=1)


        # cv2.imwrite(r'D:\aoyang\test_img\self.img_zero_all.jpg', self.img_zero_all)
        # cv2.imwrite(r'D:\aoyang\test_img\self.img_zero_only.jpg', img_zero_only)
        # cv2.imwrite(r'D:\aoyang\test_img\self.got_black_img.jpg', got_black_img)

        # 检测散晶
        _, got_black_img = cv2.threshold(got_black_img, 200, 255, cv2.THRESH_BINARY)
        contours, hier = cv2.findContours(got_black_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        if len(contours)<50:
            for obj in contours:
                # area_num = cv2.contourArea(obj)
                rect = cv2.minAreaRect(obj)
                (x, y), (w, h), ang = rect
                area_numr = w * h
                # print((x, y),area_numr, self.rect_avg_x * self.rect_avg_y * 10,self.rect_avg_x * self.rect_avg_y * 0.4)
                if  self.rect_avg_x * self.rect_avg_y * 5<area_numr or  area_numr <  self.rect_avg_x * self.rect_avg_y *0.95 or cv2.contourArea(obj)<5:
                    continue
                if x < 10 or y < 10 or x + w > self.th2.shape[1] - 10 or y + h > self.th2.shape[0] - 10:
                    continue
                # if judge_value_ratio(self.imgGray, obj, self.thresh_sanjing, self.rect_avg_x*self.rect_avg_y):
                #     self.ng_sanjing.append((x, y))
        # if len(self.ng_sanjing)>50:
        #     self.ng_sanjing = []


    def get_contours(self):
        th2 = self.th2

        # # ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # ret2, th2 = cv2.threshold(self.imgGray, 30, 255, cv2.THRESH_BINARY_INV )
        # kernel_square =  np.ones((3, 3), np.uint8)
        # th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel_square)
        # self.th2 = th2

        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL

        # 让添加
        self.img_zero_all = np.zeros(self.th2.shape, dtype=np.uint8)
        cv2.fillPoly(self.img_zero_all, contours, 255)
        # cv2.imwrite(r'D:\aoyang\test_img\img_zero_allimgchip.jpg', self.img_zero_all)
        # self.img_zero_all = cv2.drawContours(self.img_zero_all , contours, -1, 255, -1)


        contour_list = []
        area_list = []
        # ang_list = []

        contourArea_list = []

        if self.chip_num>9000:
            cv_area_min_temp = 5
        else:
            cv_area_min_temp = 20

        for obj in contours:

            area_num_count = cv2.contourArea(obj)
            (x, y), (w, h), ang = cv2.minAreaRect(obj)
            area_num = w*h
            # print(area_num)
            if area_num < cv_area_min_temp:#CFGPARAM.cv_area_min:
                continue
            if area_num > CFGPARAM.cv_area_max or max(w,h)>200:
                continue
            contourArea_list.append(area_num_count)
            area_list.append(w * h)
            # ang_list.append(abs(ang))

            contour_list.append(obj)
        area_list.sort()
        # ang_list.sort()
        contourArea_list.sort()

        if len(contourArea_list)==0:
            return False

        area_list_len = len(area_list)//2
        diff_len = int(len(area_list)*0.05)
        # start_got_temp = int(max(area_list_len - diff_len, int(len(area_list) - self.chip_num // 10)))
        # stop_got_temo = int(len(area_list) + self.chip_num // 10)
        # if  start_got_temp< stop_got_temo:
        #     avg_area = np.average(area_list[start_got_temp:stop_got_temo])
        # else:
        #     avg_area = np.average(area_list[int(area_list_len - diff_len):int( area_list_len+ diff_len)])
        avg_area = np.average(area_list[int(area_list_len + diff_len*6):int(area_list_len + diff_len*8)])
        # avg_area = np.average(tem)
        # avg_area = np.average(area_list[area_list_len-diff_len:area_list_len+diff_len])
        # avg_area = np.average(area_list[max(area_list_len - diff_len, int(len(area_list) - self.chip_num // 5 * 2)):int(
        #     len(area_list) - self.chip_num // 5)])
        CONFIGCONSTANT = CONFIGCONSTANTPARAM()
        CONFIGCONSTANT.get_log()
        CONFIGCONSTANT.write_log.info("矩形的面积的平均值："+self.img_name+"：{}".format(avg_area))

        area_list_len = len(contourArea_list)//2
        diff_len = int(len(contourArea_list)*0.05)
        # start_got_temp = int(max(area_list_len-diff_len,int(len(contourArea_list)-self.chip_num//10)))
        # stop_got_temp = int(len(contourArea_list)+self.chip_num//5)
        # if start_got_temp<stop_got_temp:
        #     self.avg_contourArea = np.average(contourArea_list[start_got_temp:stop_got_temp])
        # else:
        #     self.avg_contourArea = np.average(contourArea_list[int(area_list_len - diff_len):int( area_list_len+ diff_len)])
        self.avg_contourArea = np.average(contourArea_list[int(area_list_len + diff_len*6):int(area_list_len + diff_len*8)])
        # self.avg_contourArea = np.average(contourArea_list[area_list_len-diff_len:area_list_len+diff_len])
        CONFIGCONSTANT.write_log.info("矩形的contourArea面积的平均值："+self.img_name+"：{}".format(self.avg_contourArea))


        # area_list_len = len(ang_list)//2
        # diff_len = int(len(ang_list)*0.1)
        # self.avg_angle = np.average(ang_list[area_list_len-diff_len:area_list_len+diff_len])
        # CONFIGCONSTANT.write_log.info("矩形的角度的平均值："+self.img_name+"：{}".format(self.avg_angle))


        ret2, th2_b = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours_b, hier = cv2.findContours(th2_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        hull_list_sanjing = []
        for contour in contours_b:
            area_big = cv2.contourArea(contour)
            if area_big < 10 * self.avg_contourArea:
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
            area_contour = cv2.contourArea(obj)
            # if  self.avg_contourArea * 0.25<area_contour < self.avg_contourArea * 0.98 or avg_area * 0.25<area_num < avg_area * 0.98:
            #     print('aaaaa')
            if avg_area>30:
                if  self.avg_contourArea * 0.25<area_contour < self.avg_contourArea * 0.8 or avg_area * 0.25<area_num < avg_area * 0.88:
                    # print('aaa')
                    if x < 50 or y < 50 or x + w > self.th2.shape[1] -50 or y + h > self.th2.shape[0] - 50:
                        pass
                    # else:
                    #     if self.thresh_sechano !=0  :  # 残晶的情况
                    #         cont_big, is_nofill = judge_canjing(self.imgGray, obj, self.thresh_sechano, aa)
                    #
                    #         if is_nofill and avg_area * 0.25 < cont_big < avg_area * CFGPARAM.cv_canjing:
                    #             self.ng_canjing.append([x, y])


                    # if self.thresh_sechano !=0 and "BFB0N32G" not in self.chip_type[:-1] :  # 残晶的情况
                    #     cont_big, is_nofill = judge_canjing(self.imgGray, obj, self.thresh_sechano, aa)
                    #     # if cont_big > 600:
                    #     #     continue
                    #     # print(cont_big, area_num, self.avg_contourArea, avg_area * 0.95)
                    #
                    #     if self.chip_type[:-1] == 'BDC0J18' or self.chip_type[:-1] == 'BDW0J19':
                    #         if is_nofill and avg_area * 0.25 < cont_big < avg_area * 0.5:
                    #             self.ng_canjing.append([x, y])
                    #     else:
                    #         if is_nofill and avg_area * 0.25 < cont_big < avg_area * CFGPARAM.cv_canjing:
                    #             self.ng_canjing.append([x, y])


            if area_num < avg_area*0.4:
                continue
            if area_num > avg_area*10:
                continue
            if 3*avg_area<area_num<avg_area*9:
                box_area = cv2.boundingRect(obj)
                x, y,w, h = int(box_area[0]),int(box_area[1]),int(box_area[2]),int(box_area[3])
                img_double = self.imgGray[y:y+h, x:x+w]
                _, th2_double = cv2.threshold(img_double, 50, 255, cv2.THRESH_BINARY_INV )
                #记录白色点的个数：
                whitepointscount = np.sum(th2_double == 255)
                if whitepointscount>w*h*0.8 and whitepointscount>avg_area*2:
                    self.contour_double_rect.append(box_area)

            self.contours_list.append(obj)

            if abs(ang) > 45:


                rect_x += rect[1][1]
                rect_y += rect[1][0]


            else:
                rect_x += rect[1][0]
                rect_y += rect[1][1]


            if 2.1*avg_area >area_num > avg_area*0.8:
                try:
                    self.centroids.append((rect[0][0], rect[0][1]))
                except:
                    pass
                    # print('rect', rect)
                    # input()

        self.rect_avg_x = rect_x/(len(self.contours_list)+0.000001)
        self.rect_avg_y = rect_y/(len(self.contours_list)+0.000001)

        CONFIGCONSTANT.write_log.info("矩形的宽和高的平均值："+self.img_name+"宽：{}， 高：{}".format(self.rect_avg_x, self.rect_avg_y))
        # img_zero = np.zeros(self.th2.shape, dtype=np.uint8)
        # img_zero = cv2.drawContours(img_zero, self.contours_list, -1, 255, -1)
        # cv2.imwrite(r'D:\aoyang\test_img\thsrc.jpg', img_zero)
        return True

        '''
        2024-10-20 17:01:59,479 [INFO] merge_methods.78 root:	yolo 检测：HALM241015035411AA020_BPB0J44N_12699.JPG：defaultdict(<class 'list'>, {'plbq': [[1841, 1055]], 'jjby': [[281, 2014], [913, 1991]]})
        '''
    def get_space(self):
        # 将坐标转换为NumPy数组
        # 更新 self.centroids


        # if self.chip_type[:-1]=='GFB0F19':
        #     return

        coords = np.array(self.centroids)
        # print('aaa', coords)
        if len(coords)==0:
            return
        tree = cKDTree(coords)
        # 初始化最近邻距离总和


        dist_sum_y = 0
        dist_sum_x = 0
        # 计算每个点的最近邻距离
        dist_sum_x_num = 0
        dist_sum_y_num = 0
        for i, coord in enumerate(coords):
            # cv2.circle(img_content, coord, 5, (0, 255, 0), -1)

            # 计算除自身外的最近邻
            dist, ind = tree.query(coord, 18)

            got_point_y, got_distance_y = get_min_distance(ind, coords, 0, [self.rect_avg_x, self.rect_avg_y])
            got_point_x, got_distance_x = get_min_distance( ind, coords, 1, [self.rect_avg_x, self.rect_avg_y])

            if got_point_x is not None:
                dist_sum_x += got_distance_x
                dist_sum_x_num+=1

            if got_point_y is not None:
                dist_sum_y += got_distance_y
                dist_sum_y_num+=1


        # 计算平均间距
        self.average_distance_x = dist_sum_x / (dist_sum_x_num+0.0001)
        self.average_distance_y = dist_sum_y / (dist_sum_y_num+0.0001)
        self.ng_crowd = []# 格式为中心点
        # print("Average Distance:", self.average_distance_x, self.average_distance_y)
        CONFIGCONSTANT = CONFIGCONSTANTPARAM()
        CONFIGCONSTANT.get_log()
        CONFIGCONSTANT.write_log.info("矩形的x和y方向间距的平均值："+self.img_name+"宽：{}， 高：{}".format(self.average_distance_x, self.average_distance_y))

        # if min(abs(self.average_distance_x-self.rect_avg_x), abs(self.average_distance_y-self.rect_avg_y))<6.1:
        #     kernel_square = np.ones((5, 5), np.uint8)
        #     # kernel_square = cv2.getStructuringElement(cv2.MORPH_RECT, (kerner_numx, kerner_numy))
        #     th2 = cv2.morphologyEx(self.th2, cv2.MORPH_OPEN, kernel_square)
        #
        #     cv2.imwrite(r'D:\aoyang\code_my\self.th22.jpg', th2)
        #     contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        #
        #     self.centroids = []
        #     self.ng_ang = []
        #     avg_area = self.rect_avg_y*self.rect_avg_x
        #     # self.ng_miss = []# 缺失的情况
        #     for obj in contours:
        #         rect = cv2.minAreaRect(obj)
        #         (x, y), (w, h), ang = rect
        #         area_num = w * h
        #         if 2.1 * avg_area > area_num > avg_area * 0.6:
        #             center_x = int(rect[0][0])
        #             center_y = int(rect[0][1])
        #             self.centroids.append((center_x, center_y))

        # 间距过小的情况，通过这里进行整合
        if self.chip_num >3000:
            if self.average_distance_x - self.rect_avg_x < 8:
                dis_x = (self.thresh_crowd-0.2) * (self.average_distance_x - self.rect_avg_x) #- 1.5  np.floor(
            elif 8<=self.average_distance_x - self.rect_avg_x < 10.8:
                dis_x = (self.thresh_crowd+0.01) * (self.average_distance_x - self.rect_avg_x) #- 1.5  np.floor(
            elif 10.8<=self.average_distance_x - self.rect_avg_x < 14.1:
                dis_x = (self.thresh_crowd+0.2) * (self.average_distance_x - self.rect_avg_x) #- 1.5  np.floor(
            else:
                dis_x = self.thresh_crowd * (self.average_distance_x - self.rect_avg_x)
            if self.average_distance_y - self.rect_avg_y < 8:
                dis_y = (self.thresh_crowd-0.2)  * (self.average_distance_y - self.rect_avg_y) #- 1.5  np.floor
            elif 8<=self.average_distance_y - self.rect_avg_y < 10.8:
                dis_y = (self.thresh_crowd+0.01)  * (self.average_distance_y - self.rect_avg_y) #- 1.5  np.floor
            elif 10.8<=self.average_distance_y - self.rect_avg_y < 14.1:
                dis_y = (self.thresh_crowd+0.2)  * (self.average_distance_y - self.rect_avg_y) #- 1.5  np.floor
            else:
                dis_y =  self.thresh_crowd  * (self.average_distance_y - self.rect_avg_y)
        else:
            if self.average_distance_x - self.rect_avg_x < 8:
                dis_x = (self.thresh_crowd-0.2) * (self.average_distance_x - self.rect_avg_x) #- 1
            elif self.average_distance_x - self.rect_avg_x < 10.8 :
                dis_x = (self.thresh_crowd+0.01) * (self.average_distance_x - self.rect_avg_x) #- 1.5  np.floor(
            elif 10.8<=self.average_distance_x - self.rect_avg_x < 14.1:
                dis_x = (self.thresh_crowd + 0.2) * (self.average_distance_x - self.rect_avg_x)  # - 1.5  np.floor(
            else:
                dis_x = (self.thresh_crowd+0.00025) * (self.average_distance_x - self.rect_avg_x)
            if self.average_distance_y - self.rect_avg_y < 8:
                dis_y = (self.thresh_crowd-0.2)  * (self.average_distance_y - self.rect_avg_y)
            elif self.average_distance_y - self.rect_avg_y < 10.8:
                dis_y = (self.thresh_crowd+0.01)  * (self.average_distance_y - self.rect_avg_y) #- 1.5  np.floor
            elif 10.8<=self.average_distance_y - self.rect_avg_y < 14.1:
                    dis_y = (self.thresh_crowd + 0.2) * (self.average_distance_y - self.rect_avg_y)  # - 1.5  np.floor
            else:
                dis_y =  (self.thresh_crowd) * (self.average_distance_y - self.rect_avg_y)


        if self.chip_num>5000:
            if self.average_distance_x - self.rect_avg_x < 10.8:
                dis_x_big =  (self.average_distance_x - self.rect_avg_x)*1.7
            elif 10.8<=self.average_distance_x - self.rect_avg_x < 15:
                dis_x_big =  (self.average_distance_x - self.rect_avg_x)*1.6
            else:
                dis_x_big =  (self.average_distance_x - self.rect_avg_x)*1.5

            if self.average_distance_y - self.rect_avg_y <10.8:
                dis_y_big = 1.8 * (self.average_distance_y - self.rect_avg_y) #- 1.5
            elif 10.8<=self.average_distance_y - self.rect_avg_y < 15:
                dis_y_big = 1.5 * (self.average_distance_y - self.rect_avg_y) #- 1.5
            else:
                dis_y_big = 1.7 * (self.average_distance_y - self.rect_avg_y) #- 1.5
        else:
            if self.average_distance_x - self.rect_avg_x < 10.8:
                dis_x_big = (self.average_distance_x - self.rect_avg_x) * 2.2

            elif 10.8<=self.average_distance_x - self.rect_avg_x < 14.1:
                dis_x_big = (self.average_distance_x - self.rect_avg_x) * 1.5
            else:
                dis_x_big = (self.average_distance_x - self.rect_avg_x) * 2


            if self.average_distance_y - self.rect_avg_y < 10.8:
                dis_y_big = 1.8 * (self.average_distance_y - self.rect_avg_y)  # - 1.5

            elif 10.8<=self.average_distance_y - self.rect_avg_y < 14.1:
                dis_y_big = 1.5 * (self.average_distance_y - self.rect_avg_y)  # - 1.5

            else:
                dis_y_big = 1.7* (self.average_distance_y - self.rect_avg_y)  # - 1.5

        coords = np.array(self.centroids)
        tree = cKDTree(coords)

        for i, coord in enumerate(coords):
            # if coord[0] < 50 or coord[1] < 50 or coord[0] > self.th2.shape[1] - 50 or coord[1] > self.th2.shape[0] - 50:
            #     continue

            # 计算除自身外的最近邻
            dist, ind = tree.query(coord, 18)

            got_point_up, got_distance_up, got_point_down, got_distance_down = get_min_distance_direction( ind, coords,
                                                                                                          0,  dis_rect=[self.average_distance_x, self.average_distance_y], dist=dist)

            got_point_left, got_distance_left, got_point_right, got_distance_right = get_min_distance_direction( ind,
                                                                                                                coords, 1,  dis_rect=[self.average_distance_x, self.average_distance_y], dist=dist)



            #
            if got_point_left is not None:
                # print("1111got_distance_left - self.rect_avg_x, dis_x", got_distance_left - self.rect_avg_x, dis_x)

                if abs(got_distance_left - self.rect_avg_x) < dis_x:# and got_distance_left-self.rect_avg_x>0
                    # print("1111got_distance_left - self.rect_avg_x, dis_x", got_distance_left - self.rect_avg_x, dis_x)

                    self.ng_crowd.append(got_point_left)
                elif dis_x_big < (got_distance_left - self.rect_avg_x) < (
                                self.average_distance_x - self.rect_avg_x) * 2:
                    # print("2222got_distance_left - self.rect_avg_x, dis_x", got_distance_left - self.rect_avg_x, dis_x_big)

                    self.ng_crowd.append(got_point_left)
            if got_point_right is not None:

                if abs(got_distance_right - self.rect_avg_x) < dis_x :#  and  got_distance_right-self.rect_avg_x>0
                    # print("33333333333333got_distance_right - self.rect_avg_x, dis_x", got_distance_right - self.rect_avg_x, dis_x)
                    self.ng_crowd.append(got_point_right)

                elif dis_x_big < (got_distance_right - self.rect_avg_x) < (
                                self.average_distance_x - self.rect_avg_x) * 3:
                    # print("4444444444got_distance_right - self.rect_avg_x, dis_x", got_distance_right - self.rect_avg_x, dis_x_big)

                    self.ng_crowd.append(got_point_right)


            if got_point_up is not None:

                if abs(got_distance_up - self.rect_avg_y) < dis_y and got_distance_up-self.rect_avg_y>0:
                    # print("5555555555555got_distance_up - self.rect_avg_x, dis_x", got_distance_up - self.rect_avg_y, dis_y)

                    self.ng_crowd.append(got_point_up)
                elif dis_y_big < (got_distance_up - self.rect_avg_y) < (
                                self.average_distance_y - self.rect_avg_y) * 5:
                    # print(got_distance_up - self.rect_avg_y, dis_y_big)
                    # print("6666666666666666666got_distance_up ")

                    self.ng_crowd.append(got_point_up)

            if got_point_down is not None:
                # print("7777777777777777777777got_distance_down - self.rect_avg_x, dis_x",
                #       got_distance_down - self.rect_avg_y, dis_y, self.average_distance_y , self.rect_avg_y)
                # print("888888888888888888888got_distance_down", dis_y_big, got_distance_down, self.rect_avg_y)

                if abs(got_distance_down - self.rect_avg_y) < dis_y and got_distance_down-self.rect_avg_y>0:
                    # print("7777777777777777777777got_distance_down - self.rect_avg_x, dis_x", got_distance_down - self.rect_avg_y, dis_y)

                    self.ng_crowd.append(got_point_down)
                elif  dis_y_big <(got_distance_down - self.rect_avg_y) < (self.average_distance_y - self.rect_avg_y)*5:
                    # print( "888888888888888888888got_distance_down", dis_y_big, got_distance_down, self.rect_avg_y,got_distance_down - self.rect_avg_y)
                    self.ng_crowd.append(got_point_down)


    def get_hollow(self):
        self.ng_noline = False
        self.ng_hollow = False
        # 只挑选 范围内的尺寸；得到小黑框


        '''
        '''
        img_zero = np.zeros(self.th2.shape, dtype=np.uint8)
        # start_t = time.time()
        # for contour in self.contours_list:
        #     cv2.fillPoly(img_zero, [contour], 255)
        cv2.fillPoly(img_zero, self.contours_list, 255)
        # img_zero = cv2.drawContours(img_zero, self.contours_list, -1, 255, -1)
        # cv2.imwrite(r'D:\aoyang\test_img\1.jpg', img_zero)
        # print('cont time:', time.time()-start_t)
        # TODO 修改成间距的2倍
        try:
            diff_x =max(8, self.average_distance_x-self.rect_avg_x)
            diff_y = max(8, self.average_distance_y-self.rect_avg_y)
        except:
            self.average_distance_x =  1.8*self.rect_avg_x
            self.average_distance_y = 1.8 * self.rect_avg_y
            diff_x =max(8, self.average_distance_x-self.rect_avg_x)
            diff_y = max(8, self.average_distance_y-self.rect_avg_y)
        dis_x_direction = int(diff_x)*2+5
        dis_y_direction = int(diff_y)*2+5
        if self.chip_num>9000:
            dis_x_direction = dis_x_direction*5
            dis_y_direction = dis_y_direction*5
        kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (dis_x_direction, dis_y_direction))
        img_zero_big1 = cv2.dilate(img_zero, kernel_rect, iterations=1)
        cv2.imwrite(r'D:\aoyang\test_img\img_zero_big1.jpg', img_zero_big1)

        contours, hier = cv2.findContours(img_zero_big1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL

        big_contour = []
        area_big_list = []
        hull_list = []# 凸包
        for contour in contours:
            area_num = cv2.contourArea(contour)
            area_big = cv2.contourArea(contour)
            if area_big > 50* self.rect_avg_x*self.rect_avg_y:
                big_contour.append(cv2.convexHull(contour))
            if  area_num<self.imgGray.shape[1]*0.002*self.imgGray.shape[0]:
                continue
            area_big = cv2.contourArea(contour)
            box_info = cv2.boundingRect(contour)
            if not(box_info[0]<50  or box_info[1]<50 or (box_info[1]+box_info[3])>img_zero_big1.shape[0]-50 or (box_info[0]+box_info[2])>img_zero_big1.shape[1]-50):
                area_big_list.append(area_big)
            hull_list.append(cv2.convexHull(contour))


        max_len = int(max(self.rect_avg_x, self.rect_avg_y)*3)
        kernel_square =  np.ones((max_len, max_len), np.uint8)
        img_zero = cv2.morphologyEx(img_zero, cv2.MORPH_CLOSE, kernel_square)
        img_zero = cv2.morphologyEx(img_zero, cv2.MORPH_OPEN, kernel_square)
        ret2, th2 = cv2.threshold(img_zero, 200, 255, cv2.THRESH_BINARY)
        # cv2.imwrite(r'D:\aoyang\test_img\img_zero_big1.jpg', img_zero_big1)
        # cv2.imwrite(r'D:\aoyang\test_img\img_zero.jpg', img_zero)
        th2_hull = np.zeros(th2.shape, dtype=np.uint8)

        cv2.fillPoly(th2_hull, hull_list, 255)
        # th2_hull = cv2.drawContours(th2, hull_list, -1, 255, -1)
        th2_hull = cv2.morphologyEx(th2_hull, cv2.MORPH_CLOSE, kernel_square)
        th2 = th2_hull

        mask = np.where(th2 == 255)
        num_white_pixels = mask[0].size
        mask_small = np.where(img_zero_big1 == 255)
        num_white_pixels_small = mask_small[0].size
        try:
            ratio_num = num_white_pixels_small * 1.0 / num_white_pixels
        except:
            ratio_num = 1


        chip_num = self.chip_num##int(self.img_name[:-4].split('_')[-1])
        CONFIGCONSTANT = CONFIGCONSTANTPARAM()
        CONFIGCONSTANT.get_log()
        if len(area_big_list) > 1  and chip_num>3000:#and min(area_big_list) > num_white_pixels // 10
            CONFIGCONSTANT.write_log.info(
                "整行或整列异常：" + self.img_name + "分割个数：{}".format(len(contours)))

            self.ng_noline = True

        if ratio_num < self.thresh_hollow-0.2 and chip_num>5000 :#
            # print('空洞异常')
            self.ng_hollow = True
            CONFIGCONSTANT.write_log.info(
                "空洞异常：" + self.img_name + "占比为：{}".format(ratio_num))

        elif ratio_num < self.thresh_hollow-0.4  and 1000<chip_num<2000:#
            # print('空洞异常')
            self.ng_hollow = True
            CONFIGCONSTANT.write_log.info(
                "空洞异常：" + self.img_name + "占比为：{}".format(ratio_num))
        elif ratio_num < self.thresh_hollow-0.1  and 2000<=chip_num<=5000:#
            # print('空洞异常')
            self.ng_hollow = True
            CONFIGCONSTANT.write_log.info(
                "空洞异常：" + self.img_name + "占比为：{}".format(ratio_num))
        img_zero_only = np.zeros(self.th2.shape, dtype=np.uint8)


        cv2.fillPoly(img_zero_only, big_contour, 255)
        # img_zero_only = cv2.drawContours(img_zero_only, big_contour, -1, 255, -1)
        img_zero_only = cv2.morphologyEx(img_zero_only, cv2.MORPH_CLOSE, kernel_square)
        # 创建一个3x3的矩形结构元素
        # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        # 应用膨胀操作

        ret2, th2 = cv2.threshold(img_zero, 200, 255, cv2.THRESH_BINARY)
        # cv2.imwrite(r'D:\aoyang\code_my\th2ng.jpg', th2)

        # 使用copyMakeBorder添加10像素宽的黑色边框
        th2 = cv2.copyMakeBorder(th2, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=[0])
        self.th2_forchip = th2
        self.contours_chip, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL

    def get_chip_method(self):
            self.x_got, self.y_got, self.w_got, self.h_got = 100000, 100000, 0, 0  # self.hull_list_sanjing

            img_shape = self.th2_forchip.shape

            for contour in self.contours_chip:
                # if cv2.contourArea(contour) < num_white_pixels // 10:
                #     continue
                x, y, w, h = cv2.boundingRect(contour)


                is_in = False

                if x<50 or y<50 or x+w>img_shape[1]-50 or y+h>img_shape[0]-50:
                    is_in = True
                    continue



                for hull_contour in self.hull_list_sanjing:

                    dist = cv2.pointPolygonTest(hull_contour, (x, y), measureDist=False)

                    if dist != -1:
                        is_in = True
                        break
                if is_in:
                    continue

                self.x_got = min(x, self.x_got)
                self.y_got = min(y, self.y_got)
                self.w_got = max(self.w_got, w)

                self.h_got = max(self.h_got, h)

            if self.x_got == 100000:
                self.x_got = 0
                self.y_got = 0
                self.down = self.imgGray.shape[0]
                self.right = self.imgGray.shape[1]
            else:
                self.x_got = max(0, self.x_got - 300)
                self.y_got = max(0, self.y_got - 300)
                self.right = min(self.x_got + self.w_got + 600, self.imgGray.shape[1])
                self.down = min(self.y_got + self.h_got + 600, self.imgGray.shape[0])

            self.imgchip = self.imgGray[self.y_got:self.down, self.x_got:self.right]
            # if self.imgchip is None:
            #     self.imgchip = self.imgGray
            # cv2.imwrite(r'D:\aoyang\code_my\imgchip.jpg', self.imgchip)

    def get_inchip(self):
        '''
        判断芯粒是否在指定的芯粒区区域
        :return:
        '''
        chip_ang = []
        if len(self.ng_ang) > 0:
            for point in self.ng_ang:
                if self.x_got<point[0]<self.right and self.y_got<point[1]<self.down:
                    chip_ang.append(point)
            self.ng_ang = chip_ang

        chip_crowd = []
        if len(self.ng_crowd) > 0:
            for point in self.ng_crowd:
                if self.x_got < point[0] < self.right and self.y_got < point[1] < self.down:
                    chip_crowd.append(point)
            self.ng_crowd = chip_crowd

        chip_miss = []

        if len(self.ng_miss) > 0:
            for point in self.ng_miss:
                if self.x_got < point[0] < self.right and self.y_got < point[1] < self.down:
                    chip_miss.append(point)
            self.ng_miss = chip_miss
        chip_secha = []
        if len(self.ng_secha) > 0:
            for point in self.ng_secha:
                if self.x_got < point[0] < self.right and self.y_got < point[1] < self.down:
                    chip_secha.append(point)
            self.ng_secha = chip_secha

        chip_canjing = []
        if len(self.ng_canjing) > 0:
            for point in self.ng_canjing:
                if self.x_got < point[0] < self.right and self.y_got < point[1] < self.down:
                    chip_canjing.append(point)
            self.ng_canjing = chip_canjing


        got_point = []
        for point_rect in self.contour_double_rect:
            x,y, w,h = point_rect
            point = (int(x+w/2), int(y+h/2))
            is_in = False

            for cv_hull in self.hull_list_sanjing:
                if cv2.pointPolygonTest(cv_hull, tuple(point), False) >= 0:
                    is_in = True
                    break
            if not is_in:
                got_point.append(point_rect)
        self.contour_double_rect = got_point

        if self.chip_num <200:
            self.ng_miss = []
            self.ng_secha = []
            self.ng_canjing = []
            self.ng_sanjing = []

            self.contour_double_rect = []
    def point_in_convex_hull(self):
        '''
        排除标签区
        :return:
        '''
        # 除去因为白线造成的残晶
        ret2, th2 = cv2.threshold(self.imgGray, 225, 255, cv2.THRESH_BINARY)
        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        self.hull_list_whiteside = []
        max_area = 0
        for contour in contours:
            area_big = cv2.contourArea(contour)
            if area_big>max_area:
                max_area = area_big
            if area_big < 500 * self.rect_avg_x * self.rect_avg_y:
                continue
            self.hull_list_whiteside.append(contour)
        img_zero = np.zeros(th2.shape, dtype=np.uint8)
        # start_t = time.time()
        # for contour in self.contours_list:
        #     cv2.fillPoly(img_zero, [contour], 255)
        # print(max_area, self.hull_list_whiteside)
        cv2.fillPoly(img_zero, self.hull_list_whiteside, 255)
        # cv2.imwrite(r'D:\aoyang\test_img\img_zeroaaa.jpg', img_zero)
        # 定义结构元素
        try:
            box_temp = int(max(self.rect_avg_x+25, self.rect_avg_y+25))
        except:
            box_temp = 100
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (box_temp, box_temp))

        # 执行腐蚀操作
        eroded = cv2.erode(img_zero, kernel, iterations=1)
        # cv2.imwrite(r'D:\aoyang\test_img\img_zero1.jpg', eroded)

        ret2, th2 = cv2.threshold(eroded, 240, 255, cv2.THRESH_BINARY)
        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        got_point = []
        if len(self.hull_list_whiteside):
            for point in self.ng_canjing:
                is_in = False

                for cv_hull in contours:
                    if cv2.pointPolygonTest(cv_hull, tuple(point), False) >= 0:
                        is_in = True
                        break
                if is_in:
                    got_point.append(point)
            self.ng_canjing = got_point

        ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        self.hull_list_sanjing = []
        for contour in contours:
            area_big = cv2.contourArea(contour)
            if area_big < 10 * self.rect_avg_x * self.rect_avg_y:
                continue

            self.hull_list_sanjing.append(cv2.convexHull(contour))
        # got_point = []
        # for point in self.ng_sanjing:
        #     is_in = False
        #
        #     for cv_hull in self.hull_list_sanjing:
        #         if cv2.pointPolygonTest(cv_hull, tuple(point), False) >= 0:
        #             is_in = True
        #             break
        #     if not is_in:
        #         got_point.append(point)
        # self.ng_sanjing = got_point

        got_point = []
        for point in self.ng_canjing:
            is_in = False

            for cv_hull in self.hull_list_sanjing:
                if cv2.pointPolygonTest(cv_hull, tuple(point), False) >= 0:
                    is_in = True
                    break
            if not is_in:
                got_point.append(point)
        self.ng_canjing = got_point

        got_point = []
        for point in self.ng_crowd:
            is_in = False
            point = (int(point[0]), int(point[1]))
            for cv_hull in self.hull_list_sanjing:
                if cv2.pointPolygonTest(cv_hull, tuple(point), False) >= 0:
                    is_in = True
                    break
            if not is_in:
                got_point.append(point)
        self.ng_crowd = got_point

        if len(self.ng_crowd)>100:
            self.ng_hollow = False
            self.ng_noline = False
            self.ng_crowd = []

        # 获取芯粒区坐标：
    def point_in_convex_hull_yolo(self, point_dict):
        '''
        排除标签区
        :return:
        '''
        ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        self.hull_list_sanjing = []
        for contour in contours:
            area_big = cv2.contourArea(contour)
            if area_big < 5 * self.rect_avg_x * self.rect_avg_y:
                continue

            self.hull_list_sanjing.append(cv2.convexHull(contour))


        dic_result = {}
        for key in point_dict.keys():
            if key == 'sj':
                continue
            got_point = []
            for point in point_dict[key]:
                temp_point = (point[0]+self.x_got, point[1]+self.y_got)
                is_in = False
                for cv_hull in self.hull_list_sanjing:
                    if cv2.pointPolygonTest(cv_hull, tuple(temp_point), False) >= 0:
                        is_in = True
                        break
                if not is_in:
                    got_point.append(point)
            if len(got_point)>0:
                dic_result[key] = got_point
        return dic_result



        # 获取芯粒区坐标：
    # def get_angle(self):
if __name__ == '__main__':

    import time  #HAL5240902014414AA063_BPB0J44O_12700


    img_path = r'\\192.168.13.222\Results\07\HAB2241210050538AA006_BWS1Q43A_1112.JPG'
    img_path = r'C:\Users\AMT-ZHXL\Desktop\0112\HAGC241230134222BA019_BFB0F19N_2107.JPG'
    img_path = r'\\192.168.14.111\Results\02\HALM250128153335AH053_BPB0J44N_12700.JPG'
    # img_path = r'C:\Users\AMT-ZHXL\Desktop\dia\secha2\HAH3241024214551AA145_BPB0Z53E_4691.JPG'
    img_path=r'C:\Users\AMT-ZHXL\Desktop\dia\HAC5250129093444AF071_BPB0J44N_6755.JPG'#HAC5250129093444AF071_BPB0J44N_6755
    img_path = r'\\192.168.13.232\Results\03\HAHD250301064030HC077_BFB0F19L_19690.JPG'
    img_path = r'\\192.168.14.116\Results\08\HAFL250304150413BA057_BFB0I22T_19621.JPG'
    img_path = r'\\192.168.14.111\Results\10\HAF8250308040539YB028_BWR2W75B_1060.JPG'
    img_path =  r'\\192.168.14.111\Results\18\HAEF250314074948YA012_BWP1J37C_7365.JPG'
    img_path = r'F:\0318\HABP250324230151AA035_BFB0F19Q_18428.JPG'
    img_path = r'C:\Users\123\Desktop\1\13\B010X27002FCB.PNG'
    img_path = r'Z:\21\B011P11017FDL.PNG'
    img_path  =r'D:\result\111dia_normal\B011P11017FDL.PNG.jpg'
    img_path = r'Z:\23\B011P20006FDM_2551A_4014.JPG'
    img_path = r'Z:\19\B045M60002FFI.PNG'
    # img_path = r'C:\Users\123\Desktop\1\13\B013Q25002FCB.PNG'#
    # img_path = r'C:\Users\123\Desktop\1\13\B013Q25002FCB.PNG'#B013Q25002FCB
    # img_path = r'F:\dai\0119\cuomian\HADK250210024759EX043_BGB1Q42D_3899.JPG'
    # img_path = r'F:\dai\0119\sanlijing\true\HAFM250205043017CA067_BPB0X43I_4396.JPG'

    starttiem = time.time()
    info_dic = {

    }

    # self.thresh_crowd = info_dic['间距异常'][0]
    # self.thresh_hollow = min(1 - info_dic['空洞占比'] + 0.1, 0.93)
    info_dic['歪斜']=[2,0]
    info_dic['间距异常']=[0.5,0]
    info_dic['空洞占比'] =90* 0.01
    cv_method = CVRESULT(img_path, 'B045M60002FFI_1530X_20200',info_dic)
    cv_method.get_th2img(3)
    cv_method.get_contours()
    con_tme = time.time()
    print('contime:', con_tme-starttiem)
    cv_method.get_space()
    space_time = time.time()
    print('space time:', space_time-con_tme)

    cv_method.get_hollow()

    hollow_time = time.time()

    # if min(cv_method.rect_avg_x, cv_method.rect_avg_y) > 15:
    #     close_threshx = cv_method.rect_avg_x // 3
    #     close_threshx = max(3, int(close_threshx))
    #
    #     close_threshy = cv_method.rect_avg_y // 3
    #     close_threshy = max(3, int(close_threshy))
    #
    #     cv_method.get_th2img(close_threshx, close_threshy)
    #     cv_method.get_contours()
    #     cv_method.get_space()
    #     cv_method.get_hollow()
    cv_method.get_sanjing()

    cv_method.point_in_convex_hull()
    cv_method.get_chip_method()
    cv_method.get_inchip()
    print('hollow time:', space_time-hollow_time)

    print("cv_method.ng_hollow",cv_method.ng_hollow)

    print("cv_method.ng_noline",cv_method.ng_noline)
    print("cv_method.ng_hollow", cv_method.ng_hollow)
    print("cv_method.ng_ang",cv_method.ng_ang)
    print("cv_method.ng_crowd", cv_method.ng_crowd)
    print('cv_method.ng_sanjing',cv_method.ng_sanjing)
    print('cv_method.ng_miss:',cv_method.ng_miss)
    print('cv_method.ng_canjing',cv_method.ng_canjing)
    print(cv_method.ng_secha)
    print('total time ', time.time()-starttiem)
    img_draw = cv2.imread(img_path)
    for point in cv_method.ng_canjing:
        cv2.circle(img_draw, (int(point[0]), int(point[1])), 5, (0,255,0),
                   -1)  # -1表示实心圆
    # cv2.imwrite(r'D:\aoyang\code_my\2ng_crowda.jpg', img_draw)
    img_draw = cv2.imread(img_path)
    for point in cv_method.ng_sanjing:
        cv2.circle(img_draw, (int(point[0]), int(point[1])), 3, (0,0,255),
                   -1)  # -1表示实心圆
    # cv2.imwrite(r'D:\aoyang\code_my\2ng_crowdng_crowd.jpg', img_draw)
    print(cv_method.imgchip.shape)
    # cv2.imwrite(r'D:\aoyang\code_my\2ng_crowdng_crowd.jpg', cv_method.imgchip)
    # def get_angle(self):

import time
if __name__ == '__main_a_':

    src_path = r'D:\result\114_wrong\jjyc_dst'
    src_path = r'C:\Users\AMT-ZHXL\Desktop\dia\secha'
    src_path = r'C:\Users\AMT-ZHXL\Desktop\sanjing1027'
    # img_content = cv2.imread(img_path)
    # 调用函数c
    img_path = r'C:\Users\AMT-ZHXL\Desktop\ceshi1027\HAEB241026141625BA029_BPB0V37E_6899.JPG'

    starttiem = time.time()
    info_dic = {

    }

    imglist = os.listdir(src_path)
    for img_name in imglist:
        # self.thresh_crowd = info_dic['间距异常'][0]
        # self.thresh_hollow = min(1 - info_dic['空洞占比'] + 0.1, 0.93)
        info_dic['歪斜']=[2,0]
        info_dic['间距异常']=[0.5,0]
        info_dic['空洞占比'] =90* 0.01
        if not img_name.endswith('.JPG'):
            continue
        img_path = os.path.join(src_path, img_name)
        cv_method = CVRESULT(img_path, info_dic)
        cv_method.get_th2img(3)
        cv_method.get_contours()
        con_tme = time.time()
        print('contime:', con_tme-starttiem)
        cv_method.get_space()
        space_time = time.time()
        print('space time:', space_time-con_tme)

        cv_method.get_hollow()

        hollow_time = time.time()

        # if min(cv_method.rect_avg_x, cv_method.rect_avg_y) > 15:
        #     close_threshx = cv_method.rect_avg_x // 3
        #     close_threshx = max(5, int(close_threshx))
        #
        #     close_threshy = cv_method.rect_avg_y // 3
        #     close_threshy = max(5, int(close_threshy))
        #
        #     cv_method.get_th2img(close_threshx, close_threshy)
        #     cv_method.get_contours()
        #     cv_method.get_space()
        #     cv_method.get_hollow()
        cv_method.get_sanjing()
        cv_method. point_in_convex_hull()
        cv_method.get_chip_method()
        cv_method.get_inchip()
        print('hollow time:', space_time-hollow_time)

        print("cv_method.ng_hollow",cv_method.ng_hollow)

        print(cv_method.ng_noline)
        print(cv_method.ng_hollow)
        print(cv_method.ng_ang)
        print(cv_method.ng_crowd)
        print(cv_method.ng_sanjing)
        print(cv_method.ng_miss)
        print(cv_method.ng_canjing)
        print(cv_method.ng_secha)
        # img_draw = cv2.imread(img_path)
        # for point in cv_method.ng_secha:
        #     cv2.circle(img_draw, (int(point[0]), int(point[1])), 5, (0,255,0),
        #                -1)  # -1表示实心圆
        img_draw = cv2.imread(img_path)
        if cv_method.ng_sanjing:
            for point in cv_method.ng_sanjing:
                cv2.circle(img_draw, (int(point[0]), int(point[1])), 15, (0,0,255),
                           -1)  # -1表示实心圆
            # cv2.imwrite(r'D:\aoyang\code_my\2ng_crowdng_crowd.jpg', img_draw)
            cv2.imwrite(r'D:\aoyang\code_my\res_sanjing\{}'.format(img_name), img_draw)

        # def get_angle(self):