import os.path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from aoyang_utils.read_img import read_img
from aoyang_utils.logfile import CONFIGCONSTANT
from aoyang_method.methods.opencv.utils_cv.chip_utils import get_min_distance, get_min_distance_direction,\
    judge_angle_byline,judge_value_ratio,judge_canjing,judge_secha, cal_lanmo_val
class CVRESULT:
    def __init__(self, img_path, info_dic):
        self.img_path = img_path
        self.imgGray = read_img(img_path)

        self.img_name = os.path.basename(img_path)


        try:
            self.chip_num = int(self.img_name[:-4].split('_')[-1])
        except:

            self.chip_num=5000
        self.imgGray = self.imgGray#[500:-1000, 500:-1000]

        img_shape = self.imgGray.shape
        if len(img_shape)==3:
            self.imgGray = cv2.cvtColor(self.imgGray, cv2.COLOR_BGR2GRAY)

        self.thresh_ang = info_dic['歪斜'][0]
        self.thresh_crowd = 0.5 #info_dic['间距异常'][0]
        self.thresh_hollow = 0.95#min(1 - info_dic['空洞占比']+0.1, 0.93)
        self.ng_hollow=False
        self.ng_noline=False
        self.ng_sanjing = []
        self.ng_ang=[]
        self.ng_crowd=[]
        self.ng_sanjing=[]
        self.ng_miss = []
        self.ng_secha = []
        self.ng_canjing = []
        self.thresh_sanjing, self.thresh_sechano, self.thresh_secha = cal_lanmo_val(self.imgGray)


    def get_json(self):
        name_img = os.path.basename(self.img)
        # json_file = os.path.join(, )


    def get_th2img(self, kerner_numx = 3, kerner_numy= 3,):
        # ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ret2, th2 = cv2.threshold(self.imgGray, 30, 255, cv2.THRESH_BINARY_INV)
        kernel_square = np.ones((3, 3), np.uint8)
        # kernel_square = cv2.getStructuringElement(cv2.MORPH_RECT, (kerner_numx, kerner_numy))
        th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel_square)
        self.th2 = th2
        # cv2.imwrite(r'D:\result\114_wrong\result\self.th2.jpg', self.th2 )

    def get_sanjing(self):
        '''
        获取到芯粒区后；判断芯粒区之外的坐标
        :return:
        '''
        # ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ret2, th2 = cv2.threshold(self.imgGray, 30, 255, cv2.THRESH_BINARY_INV)

        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        img_zero_all = np.zeros(th2.shape, dtype=np.uint8)
        cv2.fillPoly(img_zero_all, contours, 255)
        kernel_square = np.ones((105, 105), np.uint8)
        img_zero_only = cv2.morphologyEx(img_zero_all, cv2.MORPH_CLOSE, kernel_square)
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
        cv2.imwrite(r'D:\aoyang\code_my\self.img_zero_all.jpg', self.img_zero_all)
        cv2.imwrite(r'D:\aoyang\code_my\self.img_zero_only.jpg', img_zero_only)
        cv2.imwrite(r'D:\aoyang\code_my\self.got_black_img.jpg', got_black_img)

        # 检测散晶
        _, got_black_img = cv2.threshold(got_black_img, 200, 255, cv2.THRESH_BINARY)
        contours, hier = cv2.findContours(got_black_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL

        for obj in contours:
            area_num = cv2.contourArea(obj)
            rect = cv2.minAreaRect(obj)
            (x, y), (w, h), ang = rect
            area_numr = w * h
            # print(area_num, avg_area)
            if  self.rect_avg_x * self.rect_avg_y * 10<area_numr or  area_numr< self.rect_avg_x * self.rect_avg_y * 0.6:
                continue
            if x < 10 or y < 10 or x + w > self.th2.shape[1] - 10 or y + h > self.th2.shape[0] - 10:
                continue
            if judge_value_ratio(self.imgGray, obj, self.thresh_sanjing):
                self.ng_sanjing.append((x, y))

        # 检测残晶
        got_black_img = cv2.bitwise_and(self.img_zero_all, img_zero_only)
        # cv2.imwrite(r'E:\aoyang\test_img\self.img_zero_all.jpg', self.img_zero_all)
        # cv2.imwrite(r'E:\aoyang\test_img\self.img_zero_only.jpg', img_zero_only)

        # _, got_black_img = cv2.threshold(got_black_img, 200, 255, cv2.THRESH_BINARY)
        # contours, hier = cv2.findContours(got_black_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        #
        # for obj in contours:
        #     area_num = cv2.contourArea(obj)
        #     rect = cv2.minAreaRect(obj)
        #     (x, y), (w, h), ang = rect
        #     area_numr = w * h
        #     # print(area_num, avg_area)
        #     if area_numr < self.rect_avg_x * self.rect_avg_y * 0.8:
        #         continue
        #     if x < 10 or y < 10 or x + w > self.th2.shape[1] - 10 or y + h > self.th2.shape[0] - 10:
        #         continue
        #     self.ng_miss.append((x, y))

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
        # cv2.imwrite(r'D:\aoyang\code_my\img_zero_allimgchip.jpg', self.img_zero_all)
        # self.img_zero_all = cv2.drawContours(self.img_zero_all , contours, -1, 255, -1)


        contour_list = []
        area_list = []
        ang_list = []

        contourArea_list = []



        for obj in contours:

            area_num_count = cv2.contourArea(obj)
            (x, y), (w, h), ang = cv2.minAreaRect(obj)
            area_num = w*h
            # print(area_num)
            if area_num < 70:
                continue
            if area_num > 5500 or max(w,h)>200:
                continue
            contourArea_list.append(area_num_count)
            area_list.append(w * h)
            ang_list.append(abs(ang))

            contour_list.append(obj)
        area_list.sort()
        ang_list.sort()
        contourArea_list.sort()


        area_list_len = len(area_list)//2
        diff_len = int(len(area_list)*0.1)
        avg_area = np.average(area_list[area_list_len-diff_len:area_list_len+diff_len])
        CONFIGCONSTANT.write_log.info("矩形的面积的平均值："+self.img_name+"：{}".format(avg_area))

        area_list_len = len(contourArea_list)//2
        diff_len = int(len(contourArea_list)*0.1)
        self.avg_contourArea = np.average(contourArea_list[area_list_len-diff_len:area_list_len+diff_len])
        CONFIGCONSTANT.write_log.info("矩形的contourArea面积的平均值："+self.img_name+"：{}".format(self.avg_contourArea))


        area_list_len = len(ang_list)//2
        diff_len = int(len(ang_list)*0.1)
        self.avg_angle = np.average(ang_list[area_list_len-diff_len:area_list_len+diff_len])
        CONFIGCONSTANT.write_log.info("矩形的角度的平均值："+self.img_name+"：{}".format(self.avg_angle))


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
        for obj in contour_list:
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
            if  self.avg_contourArea * 0.25<area_contour < self.avg_contourArea * 0.8 and avg_area * 0.25<area_num < avg_area * 0.85:
                if x < 50 or y < 50 or x + w > self.th2.shape[1] -50 or y + h > self.th2.shape[0] - 50:
                    pass
                else:

                    # print('AAAAA')
                    # if area_contour < self.avg_contourArea*0.8:
                    #     self.ng_miss.append([x,y])
                    if self.thresh_secha !=0 and judge_secha(self.imgGray, obj, self.thresh_secha):  # 色差的情况
                        self.ng_secha.append([x, y])

                        self.ng_miss.append([x, y])

                    elif self.thresh_sechano !=0 and judge_canjing(self.imgGray, obj, self.thresh_sechano):  # 残晶的情况
                        self.ng_miss.append([x, y])
                        self.ng_canjing.append([x, y])




            # area_num = cv2.contourArea(obj)
            # print(area_num, avg_area)
            if area_num < avg_area*0.4:
                continue
            if area_num > avg_area*5:
                continue


            self.contours_list.append(obj)

            if abs(ang) > 45:

                ang = 90 - abs(ang)
                rect_x += rect[1][1]
                rect_y += rect[1][0]

                w_img = int(h)
                h_img = int(w)

            else:
                rect_x += rect[1][0]
                rect_y += rect[1][1]

                w_img = int(w)
                h_img = int(h)

            # 进行角度检测：
            if abs(ang-self.avg_angle)>self.thresh_ang:
                x = int(x)
                y = int(y)
                img_line = self.th2[y - 2:y + h_img + 2, x - 2:x + w_img + 2]
                is_ang = judge_angle_byline(img_line, self.avg_angle+self.thresh_ang)
                if is_ang:
                    self.ng_ang.append([x, y])


            center_x = int(rect[0][0])
            center_y = int(rect[0][1])
            if 2.1*avg_area >area_num > avg_area*0.8:

                self.centroids.append((rect[0][0], rect[0][1]))

        self.rect_avg_x = rect_x/len(self.contours_list)
        self.rect_avg_y = rect_y/len(self.contours_list)

        CONFIGCONSTANT.write_log.info("矩形的宽和高的平均值："+self.img_name+"宽：{}， 高：{}".format(self.rect_avg_x, self.rect_avg_y))
        # img_zero = np.zeros(self.th2.shape, dtype=np.uint8)
        # img_zero = cv2.drawContours(img_zero, self.contours_list, -1, 255, -1)
        # cv2.imwrite(r'D:\aoyang\code_my\thsrc.jpg', img_zero)

        '''
        2024-10-20 17:01:59,479 [INFO] merge_methods.78 root:	yolo 检测：HALM241015035411AA020_BPB0J44N_12699.JPG：defaultdict(<class 'list'>, {'plbq': [[1841, 1055]], 'jjby': [[281, 2014], [913, 1991]]})
        '''
    def get_space(self):
        # 将坐标转换为NumPy数组
        # 更新 self.centroids




        coords = np.array(self.centroids)
        tree = cKDTree(coords)
        # 初始化最近邻距离总和
        dist_sum = 0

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
        self.average_distance_x = dist_sum_x / (dist_sum_x_num)
        self.average_distance_y = dist_sum_y / (dist_sum_y_num)
        self.ng_crowd = []# 格式为中心点
        # print("Average Distance:", self.average_distance_x, self.average_distance_y)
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
            if self.average_distance_x - self.rect_avg_x < 8.8:
                dis_x = (self.thresh_crowd+0.25) * (self.average_distance_x - self.rect_avg_x) #- 1.5  np.floor(
            elif 8.8<=self.average_distance_x - self.rect_avg_x < 14.1:
                dis_x = (self.thresh_crowd+0.25) * (self.average_distance_x - self.rect_avg_x) #- 1.5  np.floor(
            else:
                dis_x = self.thresh_crowd * (self.average_distance_x - self.rect_avg_x)

            if self.average_distance_y - self.rect_avg_y < 8.8:
                dis_y = (self.thresh_crowd+0.25)  * (self.average_distance_y - self.rect_avg_y) #- 1.5  np.floor
            elif 8.8<=self.average_distance_y - self.rect_avg_y < 14.1:
                dis_y = (self.thresh_crowd+0.25)  * (self.average_distance_y - self.rect_avg_y) #- 1.5  np.floor
            else:
                dis_y =  self.thresh_crowd  * (self.average_distance_y - self.rect_avg_y)
        else:
            if self.average_distance_x - self.rect_avg_x < 8.8 :
                dis_x = (self.thresh_crowd+0.25) * (self.average_distance_x - self.rect_avg_x) #- 1.5  np.floor(
            if 8.8<=self.average_distance_x - self.rect_avg_x < 14.1:
                dis_x = (self.thresh_crowd + 0.25) * (self.average_distance_x - self.rect_avg_x)  # - 1.5  np.floor(
            else:
                dis_x = (self.thresh_crowd+0.00025) * (self.average_distance_x - self.rect_avg_x)

            if self.average_distance_y - self.rect_avg_y < 8.8:
                dis_y = (self.thresh_crowd+0.22)  * (self.average_distance_y - self.rect_avg_y) #- 1.5  np.floor
            elif 8.8<=self.average_distance_y - self.rect_avg_y < 14.1:
                    dis_y = (self.thresh_crowd + 0.25) * (self.average_distance_y - self.rect_avg_y)  # - 1.5  np.floor
            else:
                dis_y =  (self.thresh_crowd) * (self.average_distance_y - self.rect_avg_y)


        if self.chip_num>5000:
            if self.average_distance_x - self.rect_avg_x < 8.8:
                dis_x_big =  (self.average_distance_x - self.rect_avg_x)*1.41
            elif 8.8<=self.average_distance_x - self.rect_avg_x < 15:
                dis_x_big =  (self.average_distance_x - self.rect_avg_x)*1.4
            else:
                dis_x_big =  (self.average_distance_x - self.rect_avg_x)*1.5

            if self.average_distance_y - self.rect_avg_y < 8.8:
                dis_y_big = 1.65 * (self.average_distance_y - self.rect_avg_y) #- 1.5
            elif 8.8<=self.average_distance_y - self.rect_avg_y < 15:
                dis_y_big = 1.35 * (self.average_distance_y - self.rect_avg_y) #- 1.5
            else:
                dis_y_big = 1.7 * (self.average_distance_y - self.rect_avg_y) #- 1.5
        else:
            if self.average_distance_x - self.rect_avg_x < 9:
                dis_x_big = (self.average_distance_x - self.rect_avg_x) * 2.2

            elif 9<=self.average_distance_x - self.rect_avg_x < 14.1:
                dis_x_big = (self.average_distance_x - self.rect_avg_x) * 1.5
            else:
                dis_x_big = (self.average_distance_x - self.rect_avg_x) * 2


            if self.average_distance_y - self.rect_avg_y < 9:
                dis_y_big = 1.8 * (self.average_distance_y - self.rect_avg_y)  # - 1.5

            elif 9<=self.average_distance_y - self.rect_avg_y < 14.1:
                dis_y_big = 1.4 * (self.average_distance_y - self.rect_avg_y)  # - 1.5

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

                if (got_distance_left - self.rect_avg_x) < dis_x:# and got_distance_left-self.rect_avg_x>0
                    print("1111got_distance_left - self.rect_avg_x, dis_x", got_distance_left - self.rect_avg_x, dis_x)

                    self.ng_crowd.append(got_point_left)
                elif dis_x_big < (got_distance_left - self.rect_avg_x) < (
                                self.average_distance_x - self.rect_avg_x) * 2:
                    print("2222got_distance_left - self.rect_avg_x, dis_x", got_distance_left - self.rect_avg_x, dis_x_big)

                    self.ng_crowd.append(got_point_left)
            if got_point_right is not None:

                if (got_distance_right - self.rect_avg_x) < dis_x :#  and  got_distance_right-self.rect_avg_x>0
                    print("33333333333333got_distance_right - self.rect_avg_x, dis_x", got_distance_right - self.rect_avg_x, dis_x)
                    self.ng_crowd.append(got_point_right)

                elif dis_x_big < (got_distance_right - self.rect_avg_x) < (
                                self.average_distance_x - self.rect_avg_x) * 3:
                    print("4444444444got_distance_right - self.rect_avg_x, dis_x", got_distance_right - self.rect_avg_x, dis_x_big)

                    self.ng_crowd.append(got_point_right)


            if got_point_up is not None:

                if (got_distance_up - self.rect_avg_y) < dis_y and got_distance_up-self.rect_avg_y>0:
                    print("5555555555555got_distance_up - self.rect_avg_x, dis_x", got_distance_up - self.rect_avg_y, dis_y)

                    self.ng_crowd.append(got_point_up)
                elif dis_y_big < (got_distance_up - self.rect_avg_y) < (
                                self.average_distance_y - self.rect_avg_y) * 5:
                    print(got_distance_up - self.rect_avg_y, dis_y_big)
                    print("6666666666666666666got_distance_up ")

                    self.ng_crowd.append(got_point_up)

            if got_point_down is not None:
                # print("7777777777777777777777got_distance_down - self.rect_avg_x, dis_x",
                #       got_distance_down - self.rect_avg_y, dis_y, self.average_distance_y , self.rect_avg_y)
                # print("888888888888888888888got_distance_down", dis_y_big, got_distance_down, self.rect_avg_y)

                if (got_distance_down - self.rect_avg_y) < dis_y and got_distance_down-self.rect_avg_y>0:
                    print("7777777777777777777777got_distance_down - self.rect_avg_x, dis_x", got_distance_down - self.rect_avg_y, dis_y)

                    self.ng_crowd.append(got_point_down)
                elif  dis_y_big <(got_distance_down - self.rect_avg_y) < (self.average_distance_y - self.rect_avg_y)*5:
                    print( "888888888888888888888got_distance_down", dis_y_big, got_distance_down, self.rect_avg_y,got_distance_down - self.rect_avg_y)
                    self.ng_crowd.append(got_point_down)


    def get_hollow(self):
        self.ng_noline = False
        self.ng_hollow = False
        # 只挑选 范围内的尺寸；得到小黑框
        img_zero = np.zeros(self.th2.shape, dtype=np.uint8)
        # start_t = time.time()
        # for contour in self.contours_list:
        #     cv2.fillPoly(img_zero, [contour], 255)
        cv2.fillPoly(img_zero, self.contours_list, 255)
        # img_zero = cv2.drawContours(img_zero, self.contours_list, -1, 255, -1)
        # cv2.imwrite(r'D:\aoyang\test_img\1.jpg', img_zero)
        # print('cont time:', time.time()-start_t)
        # TODO 修改成间距的2倍
        diff_x =max(8, self.average_distance_x-self.rect_avg_x)
        diff_y = max(8, self.average_distance_y-self.rect_avg_y)
        dis_x_direction = int(diff_x)*2+3
        dis_y_direction = int(diff_y)*2+3

        kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (dis_x_direction, dis_y_direction))
        img_zero_big1 = cv2.dilate(img_zero, kernel_rect, iterations=1)
        # cv2.imwrite(r'D:\aoyang\test_img\img_zero_big1.jpg', img_zero_big1)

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
            area_big_list.append(area_big)
            hull_list.append(cv2.convexHull(contour))


        max_len = int(max(self.rect_avg_x, self.rect_avg_y)*3)
        kernel_square =  np.ones((max_len, max_len), np.uint8)
        img_zero = cv2.morphologyEx(img_zero, cv2.MORPH_CLOSE, kernel_square)
        img_zero = cv2.morphologyEx(img_zero, cv2.MORPH_OPEN, kernel_square)
        ret2, th2 = cv2.threshold(img_zero, 200, 255, cv2.THRESH_BINARY)

        th2_hull = cv2.drawContours(th2, hull_list, -1, 255, -1)
        th2_hull = cv2.morphologyEx(th2_hull, cv2.MORPH_CLOSE, kernel_square)
        th2 = th2_hull

        mask = np.where(th2 == 255)
        num_white_pixels = mask[0].size
        mask_small = np.where(img_zero_big1 == 255)
        num_white_pixels_small = mask_small[0].size
        try:
            ratio_num = num_white_pixels_small * 1.0 / num_white_pixels
        except:
            ratio_num = 0


        chip_num = self.chip_num##int(self.img_name[:-4].split('_')[-1])

        if len(area_big_list) > 1  and chip_num>3000:#and min(area_big_list) > num_white_pixels // 10
            CONFIGCONSTANT.write_log.info(
                "整行或整列异常：" + self.img_name + "分割个数：{}".format(len(contours)))

            self.ng_noline = True

        if ratio_num < self.thresh_hollow+0.005 and chip_num>5000 :#
            # print('空洞异常')
            self.ng_hollow = True
            CONFIGCONSTANT.write_log.info(
                "空洞异常：" + self.img_name + "占比为：{}".format(ratio_num))

        elif ratio_num < self.thresh_hollow-0.05  and chip_num<2000:#
            # print('空洞异常')
            self.ng_hollow = True
            CONFIGCONSTANT.write_log.info(
                "空洞异常：" + self.img_name + "占比为：{}".format(ratio_num))
        elif ratio_num < self.thresh_hollow-0.01  and 2000<=chip_num<=5000:#
            # print('空洞异常')
            self.ng_hollow = True
            CONFIGCONSTANT.write_log.info(
                "空洞异常：" + self.img_name + "占比为：{}".format(ratio_num))
        img_zero_only = np.zeros(self.th2.shape, dtype=np.uint8)
        img_zero_only = cv2.drawContours(img_zero_only, big_contour, -1, 255, -1)
        img_zero_only = cv2.morphologyEx(img_zero_only, cv2.MORPH_CLOSE, kernel_square)
        # 创建一个3x3的矩形结构元素
        # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        # 应用膨胀操作
        # img_zero_only = cv2.dilate(img_zero_only, kernel, iterations=1)
        got_black_img = self.img_zero_all-img_zero_only
        # cv2.imwrite(r'D:\aoyang\test_img\img_zero_only.jpg', img_zero_only)

        # _, got_black_img = cv2.threshold(got_black_img, 200, 255, cv2.THRESH_BINARY)
        # contours, hier = cv2.findContours(got_black_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        # img_draw = cv2.merge([img_zero, img_zero, img_zero])
        # for obj in contours:
        #     area_num = cv2.contourArea(obj)
        #     rect = cv2.minAreaRect(obj)
        #     (x, y), (w, h), ang = rect
        #     area_numr = w * h
        #     # print(area_num, avg_area)
        #     if area_numr < self.rect_avg_x*self.rect_avg_y * 0.8:
        #         continue
        #     if x<10 or y<10 or x+w>self.th2.shape[1]-10 or y+h>self.th2.shape[0]-10:
        #         continue
        #     self.ng_sanjing.append((x, y))
            # cv2.circle(img_draw, (int(x), int(y)), 15, (0, 255, 0), -1)  # -1表示实心圆
        # cv2.imwrite(r'D:\aoyang\test_img\ng_sanjing.jpg', img_draw)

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

        if self.chip_num <200:
            self.ng_miss = []
            self.ng_secha = []
            self.ng_canjing = []
            self.ng_sanjing = []

    def point_in_convex_hull(self):
        '''
        排除标签区
        :return:
        '''
        ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours, hier = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # RETR_EXTERNAL
        self.hull_list_sanjing = []
        for contour in contours:
            area_big = cv2.contourArea(contour)
            if area_big < 10 * self.rect_avg_x * self.rect_avg_y:
                continue

            self.hull_list_sanjing.append(cv2.convexHull(contour))
        got_point = []
        for point in self.ng_sanjing:
            is_in = False

            for cv_hull in self.hull_list_sanjing:
                if cv2.pointPolygonTest(cv_hull, tuple(point), False) >= 0:
                    is_in = True
                    break
            if not is_in:
                got_point.append(point)
        self.ng_sanjing = got_point

        got_point = []
        for point in self.ng_miss:
            is_in = False

            for cv_hull in self.hull_list_sanjing:
                if cv2.pointPolygonTest(cv_hull, tuple(point), False) >= 0:
                    is_in = True
                    break
            if not is_in:
                got_point.append(point)
        self.ng_miss = got_point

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
    img_path = r'E:\BaiduNetdiskDownload\oyang\pailieyichang_chip\2_HAF3240819082238YA032_BHM0M33A_7744.JPG'
    img_path = r'E:\chip_detect\test_image\HAE7240918025557BA027_BPB0J49C_10889.JPG'
    img_path = r'E:\BaiduNetdiskDownload\oyang\pailieyichang\HAF5240907061041HZ067_BGB1Q44A_3399.JPG'
    img_path = r'D:\hui_data\tempimg\HAE1240829150954AA048_BPB0I27U_23600.JPG'
    img_path = r'D:\result\1008\kongdong\BIO725S1I_XOC1M40I-SANXING_4315.JPG'
    img_path = r'D:\result\1008\sanjing\BJNCV620K_BWC1N42A-SANXING_3907.JPG'
    img_path  = r'D:\result\pailieyichang\HAH3240905001654AA039_BPB0Z53E_4700.JPG'
    img_path = r'D:\result\1008\canjing\BJO5V3C0L_BOC1V49A-SANXING_2650.JPG'
    img_path =  r'D:\result\1008\canjing\BJO5V2V0D_BOC0W38B-SANXING_5100.JPG'
    img_path =  r'D:\result\save\canjingguokasrc1\BJO5V2V0A_BOC0W38B-SANXING_5100.JPG'#BIO5T5T1S_XOC1M40I-SANXING_4315
    # img_path =  r'D:\result\save\sanjingguokasrc1\BIO5T5T1S_XOC1M40I-SANXING_4315.JPG'#BIO5T5T1S_XOC1M40I-SANXING_4315
    img_path = r'D:\result\save\plsrc\BJO635W0I_BOC1V49A-SANXING_2642.JPG'#HAC6240830052117YB076_BGV1S44B_3177.JPG  D:\yi\pailieyichang
    img_path = r'D:\yi\pailieyichang\HAC6240830052117YB076_BGV1S44B_3177.JPG'#HAC6240830052117YB076_BGV1S44B_3177.JPG  D:\yi\pailieyichang
    img_path = r'D:\result\save\canjingguokasrc1\HAA4240421105336AA011_BOB0Z48C_4165.JPG'
    # img_path = r'D:\result\save\sanjingguokasrc1\HAA9220103063029CA025_BOB1P43B_2043.JPG'
    img_path = r'D:\result\1008\kongdong\HADB240729190250AA077_BGB1Q42F_3900.JPG'
    img_path = r'D:\aoyang\code_my\HAAO240830214824YA004_BDM0M30C_7768.JPG'
    img_path = r'D:\aoyang\code_my\HAA7240801092304AC067_BPB0J44M_12700.JPG'
    img_path = r'C:\Users\AMT-ZHXL\Desktop\10.20wrong\HALC241012083230AA038_BPB0Z53E_4699.JPG'#HALM241015035411AA020_BPB0J44N_12699
    img_path = r'C:\Users\AMT-ZHXL\Desktop\10.20wrong\HALM241015035411AA020_BPB0J44N_12699.JPG'#HALM241015035411AA020_BPB0J44N_12699
    img_path = r'C:\Users\AMT-ZHXL\Desktop\10.20wrong\HALE241018030915AA060_BPB0Z53E_4700.JPG'#HALM241015035411AA020_BPB0J44N_12699
    img_path = r'C:\Users\AMT-ZHXL\Desktop\10.20wrong\HAAL241016210053YZ007_BGB2D56B_2006.jpg'#HAF3240819082238YA032_BHM0M33A_7744
    img_path = r'D:\yi\pailieyichang\HAGA240827084032AA016_BHB0W45E_5800.jpg'#HAF3240819082238YA032_BHM0M33A_7744
    img_path = r'C:\Users\AMT-ZHXL\Desktop\dia\secha\HABP241008061122BA010_BHM0L28G_15293.JPG'#HAK5240828085753AA037_BPB0J49A_1259
    import time  #HAL5240902014414AA063_BPB0J44O_12700
    img_path = r'D:\yi\pailieyichang\HAK5240828085753AA037_BPB0J49A_1259.jpg'#HAAH240815061934EB019_BPB0I27L_22964#HAAH240815061934EB019_BPB0I27L_22964
    img_path = r'D:\yi\pailieyichang\HAAI240828213645AA022_BPB0J49E_5112.jpg'#HAAH240815061934EB019_BPB0I27L_22964#HALA240901023952AA063_BPB0J44O_12678
    img_path = r'D:\yi\pailieyichang\HAE1240901072330AA012_BPB0I27U_15105.JPG'#888888888888888888888got_distance_down 13.586291288238286 16 7.794271650381923 8.205728349618077
    img_path = r'D:\yi\pailieyichang\HAL5240902014414AA063_BPB0J44O_12700.JPG'#888888888888888888888got_distance_down 13.586291288238286 16 7.794271650381923 8.205728349618077
    # img_path = r'D:\yi\pailieyichang\HAAI240828122527AA056_BPB0J49E_8498.JPG'#888888888888888888888got_distance_down 12.304237168631047 23 10.47248438774319 12.52751561225681

    img_path = r'D:\yi\pailieyichang\HAAI240828122527AA056_BPB0J49E_8498.JPG'#HAE1240901072330AA012   HAGB241016110521AA036_BHB0W45E_1613
    # img_path = r'C:\Users\AMT-ZHXL\Desktop\dia\cuomian\HAGA241017044248AC024_BPB0I27T_23594.JPG'#HAE1240901072330AA012   HAGB241016110521AA036_BHB0W45E_1613
    img_path = r'D:\result\114_wrong\HAA1231129190233AA094_BNB1S46K-Y_1800.jpg'
    img_path  =r'D:\result\114_wrong\H1K6240718080450AD036_BFB0F19N_7518.jpg'
    # img_path = r'C:\Users\AMT-ZHXL\Desktop\dia\secha\HABP241008061122BA010_BHM0L28G_15293.JPG'
    # img_path = r'D:\result\114_wrong\jjyc_dst\aaaaaHAAI240902202944AA045_BPB0J49E_5465.JPG'
    img_path = r'C:\Users\AMT-ZHXL\Desktop\dia\wrong1022\HAGA240830055323AA008_BHB0W45E_5800.jpg'#HAAI240828213645AA022_BPB0J49E_5112(1)
    img_path = r'C:\Users\AMT-ZHXL\Desktop\dia\wrong1022\HAAI240828213645AA022_BPB0J49E_5112(1).jpg'#
    # img_path = r'D:\result\114_wrong\secha_dst\aaaaaHAA1240802075754DH062_BPB0J44K_12699.JPG'#aaaaaHAEM240801111709BA023_BHM0L28A_15290
    # img_path = r'D:\result\114_wrong\secha_dst\aaaaaHAEM240801111709BA023_BHM0L28A_15290.JPG'#aaaaaHAEM240801111709BA023_BHM0L28A_15290
    img_path = r'C:\Users\AMT-ZHXL\Desktop\ceshi1027\HAEB241026141625BA029_BPB0V37E_6899.JPG'

    # img_content = cv2.imread(img_path)
    # 调用函数c

    starttiem = time.time()
    info_dic = {

    }

    # self.thresh_crowd = info_dic['间距异常'][0]
    # self.thresh_hollow = min(1 - info_dic['空洞占比'] + 0.1, 0.93)
    info_dic['歪斜']=[2,0]
    info_dic['间距异常']=[0.5,0]
    info_dic['空洞占比'] =90* 0.01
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
    print('cv_method.ng_sanjing:',cv_method.ng_sanjing)
    print(cv_method.ng_miss)
    print(cv_method.ng_canjing)
    print(cv_method.ng_secha)
    img_draw = cv2.imread(img_path)
    for point in cv_method.ng_secha:
        cv2.circle(img_draw, (int(point[0]), int(point[1])), 5, (0,255,0),
                   -1)  # -1表示实心圆
    cv2.imwrite(r'D:\aoyang\code_my\2ng_crowda.jpg', img_draw)
    img_draw = cv2.imread(img_path)
    for point in cv_method.ng_sanjing:
        cv2.circle(img_draw, (int(point[0]), int(point[1])), 15, (0,0,255),
                   -1)  # -1表示实心圆
    cv2.imwrite(r'D:\aoyang\code_my\2ng_crowdng_crowd.jpg', img_draw)
    # def get_angle(self):

import time
if __name__ == '__main_a_':

    src_path = r'D:\result\114_wrong\jjyc_dst'
    src_path = r'C:\Users\AMT-ZHXL\Desktop\dia\secha'
    src_path = r'D:\result\114_wrong\secha_dst'
    # img_content = cv2.imread(img_path)
    # 调用函数c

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
        if cv_method.ng_miss:
            for point in cv_method.ng_miss:
                cv2.circle(img_draw, (int(point[0]), int(point[1])), 15, (0,0,255),
                           -1)  # -1表示实心圆
            # cv2.imwrite(r'D:\aoyang\code_my\2ng_crowdng_crowd.jpg', img_draw)
            cv2.imwrite(r'D:\aoyang\code_my\res_secha\{}'.format(img_name), img_draw)

        # def get_angle(self):