# -*- coding: utf-8 -*-
import os.path
import time
import cv2
import numpy as np
from scipy.spatial import cKDTree
from typing import Dict, List, Tuple, Optional, Union

# 项目模块导入
from aoyang_utils.read_img import read_img
from aoyang_utils.logfile import CONFIGCONSTANTPARAM
from aoyang_method.methods.opencv.utils_cv.chip_utils import (
    get_min_distance, get_min_distance_direction_mp,
    judge_angle_byline, judge_value_ratio, judge_canjing, judge_secha, cal_lanmo_val
)
from aoyang_utils.read_cfg import CFGPARAM


# ==================== 配置常量 ====================
class CVConfig:
    """CV检测配置常量类"""
    # 轮廓面积阈值
    AREA_MIN = CFGPARAM.cv_area_min
    AREA_MAX = CFGPARAM.cv_area_max
    # 残晶判定阈值
    CANJING_RATIO = CFGPARAM.cv_canjing
    # 间距异常阈值
    CROWD_THRESH = CFGPARAM.cv_crowd
    # 空洞异常基础阈值
    HOLLOW_BASE_THRESH = 1 - CFGPARAM.cv_hollow
    # 坐标过滤边界
    BORDER_FILTER = 50
    # 芯粒区扩展像素
    CHIP_AREA_EXTEND = 300
    # 形态学操作核尺寸系数
    KERNEL_SIZE_RATIO = {
        'dilate': 2,
        'close': 3,
        'erode': 0.2
    }


# ==================== 工具函数 ====================
def get_logger() -> CONFIGCONSTANTPARAM:
    """获取日志实例（单例封装）"""
    logger = CONFIGCONSTANTPARAM()
    logger.get_log()
    return logger


def calculate_avg_by_percentile(
    data_list: List[float],
    center_percent: float = 0.5,
    offset_percent: float = 0.05
) -> float:
    """
    基于百分位计算列表平均值（避免极值影响）

    Args:
        data_list: 数据列表
        center_percent: 中心百分位（0-1）
        offset_percent: 偏移百分位（0-1）

    Returns:
        过滤后的平均值
    """
    if not data_list:
        return 0.0

    data_list_sorted = sorted(data_list)
    center_idx = int(len(data_list_sorted) * center_percent)
    offset_idx = int(len(data_list_sorted) * offset_percent)

    start_idx = max(0, center_idx + offset_idx * 6)
    end_idx = min(len(data_list_sorted), center_idx + offset_idx * 8)

    return np.average(data_list_sorted[start_idx:end_idx])


# ==================== 核心类 ====================
class CVRESULT:
    """
    芯粒CV检测结果处理类
    负责图像预处理、特征提取、异常判定等核心逻辑
    """

    def __init__(self, img_path: str, total_name: str, info_dic: Dict):
        # 基础属性初始化
        self.img_path = total_name
        self.raw_img_path = img_path
        self.imgGray = self._load_and_preprocess_image()

        # 图像元信息
        self.img_name = os.path.basename(self.img_path)
        self.chip_type = self._parse_chip_type()
        self.chip_pianhao = self._parse_chip_pianhao()
        self.chip_num = self._parse_chip_num()

        # 阈值配置
        self.thresh_ang = 0  # 晶粒歪斜阈值
        self.thresh_crowd = CVConfig.CROWD_THRESH  # 间距异常阈值
        self.thresh_hollow = CVConfig.HOLLOW_BASE_THRESH  # 空洞异常阈值
        self.thresh_sanjing, self.thresh_sechano, self.thresh_secha = cal_lanmo_val(self.imgGray)

        # 异常标记
        self.ng_hollow: bool = False  # 空洞异常
        self.ng_noline: bool = False  # 整行缺失
        self.ng_sanjing: List[Tuple[float, float]] = []  # 散晶
        self.ng_ang: List[Tuple[float, float]] = []  # 晶粒歪斜
        self.ng_crowd: List[Tuple[float, float]] = []  # 间距异常
        self.ng_miss: List[Tuple[float, float]] = []  # 缺失
        self.ng_canjing: List[Tuple[float, float]] = []  # 残晶
        self.ng_secha: List[Tuple[float, float]] = []  # 色差

        # 几何特征
        self.rect_avg_x: float = 10.0  # 矩形平均宽度
        self.rect_avg_y: float = 10.0  # 矩形平均高度
        self.average_distance_x: float = 15.0  # X方向平均间距
        self.average_distance_y: float = 15.0  # Y方向平均间距

        # 轮廓相关
        self.th2: np.ndarray = None  # 二值化图像
        self.contours_list: List[np.ndarray] = []  # 有效轮廓列表
        self.centroids: List[Tuple[float, float]] = []  # 轮廓中心坐标
        self.contour_double_rect: List[Tuple[int, int, int, int]] = []  # 双胞轮廓

        # 芯粒区相关
        self.imgchip: Optional[np.ndarray] = None  # 芯粒区图像
        self.x_got: int = 0
        self.y_got: int = 0
        self.right: int = 0
        self.down: int = 0

        # 凸包相关
        self.hull_list_sanjing: List[np.ndarray] = []  # 散晶过滤凸包
        self.hull_list_whiteside: List[np.ndarray] = []  # 白边过滤凸包

    def _load_and_preprocess_image(self) -> np.ndarray:
        """加载并预处理图像（灰度化、尺寸过滤）"""
        img = read_img(self.raw_img_path)
        # 裁剪边界（原代码逻辑）
        img = img#[500:-1000, 500:-1000] if img.shape[0] > 1500 and img.shape[1] > 1500 else img
        # 灰度化
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def _parse_chip_type(self) -> str:
        """解析芯粒型号"""
        try:
            return self.img_name.split('_')[1]
        except (IndexError, AttributeError):
            return ""

    def _parse_chip_pianhao(self) -> str:
        """解析芯粒批号"""
        try:
            return self.img_name.split('_')[0]
        except (IndexError, AttributeError):
            return ""

    def _parse_chip_num(self) -> int:
        """解析芯粒数量"""
        try:
            return int(self.img_name[:-4].split('_')[-1])
        except (IndexError, ValueError, AttributeError):
            return 5000

    # ==================== 图像预处理 ====================
    def get_th2img(self, kernel_sizex: int = 3, kernel_sizey: int = 3) -> None:
        """
        图像二值化处理
        Args:
            kernel_size: 形态学操作核尺寸
        """
        # 根据芯粒类型设置阈值
        threshold =50 if self.chip_type == '24ABA' else 100

        if self.chip_type=='18DBA' or self.chip_type=='1734A' or self.chip_type =='1134N' or self.chip_type=='0945A' or self.chip_type =='1632H' or self.chip_type=='1530X':#True:#
            ret2, th2 = cv2.threshold(self.imgGray, threshold, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        else:
            ret2, th2 = cv2.threshold(self.imgGray, threshold, 255, cv2.THRESH_BINARY_INV)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_sizex, kernel_sizey))
            th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel)

        # 形态学闭运算

        self.th2 = th2
        cv2.imwrite(r'D:\aoyang\test_img\th2.jpg', self.th2)

    # ==================== 轮廓提取与分析 ====================
    def _filter_contours(self, contours: List[np.ndarray]) -> Tuple[List[np.ndarray], List[float], List[float]]:
        """
        过滤无效轮廓，提取有效轮廓及特征
        Args:
            contours: 原始轮廓列表
        Returns:
            有效轮廓列表、面积列表、轮廓面积列表
        """
        valid_contours = []
        area_list = []
        contour_area_list = []

        for obj in contours:
            area_contour = cv2.contourArea(obj)
            (x, y), (w, h), _ = cv2.minAreaRect(obj)
            area_rect = w * h

            # 面积过滤
            if not (CVConfig.AREA_MIN <= area_rect <= CVConfig.AREA_MAX) or max(w, h) > 200:
                continue

            valid_contours.append(obj)
            area_list.append(area_rect)
            contour_area_list.append(area_contour)

        return valid_contours, area_list, contour_area_list

    def _calculate_contour_stats(self, area_list: List[float], contour_area_list: List[float]) -> Tuple[float, float]:
        """
        计算轮廓统计特征（平均面积）
        Args:
            area_list: 矩形面积列表
            contour_area_list: 轮廓面积列表
        Returns:
            平均矩形面积、平均轮廓面积
        """
        logger = get_logger()

        avg_area = calculate_avg_by_percentile(area_list)
        avg_contour_area = calculate_avg_by_percentile(contour_area_list)

        logger.write_log.info(f"矩形的面积的平均值：{self.img_name}：{avg_area}")
        logger.write_log.info(f"矩形的contourArea面积的平均值：{self.img_name}：{avg_contour_area}")

        return avg_area, avg_contour_area

    def _process_single_contour(
        self,
        obj: np.ndarray,
        avg_area: float,
        avg_contour_area: float,
        hull_list_sanjing: List[np.ndarray]
    ) -> None:
        """
        处理单个轮廓，提取特征并判定异常
        Args:
            obj: 单个轮廓
            avg_area: 平均矩形面积
            avg_contour_area: 平均轮廓面积
            hull_list_sanjing: 散晶过滤凸包列表
        """
        rect = cv2.minAreaRect(obj)
        (x, y), (w, h), ang = rect
        area_rect = w * h
        area_contour = cv2.contourArea(obj)

        # 过滤芯粒区外的轮廓
        point = (x + w / 2, y + h / 2)
        if any(cv2.pointPolygonTest(hull, tuple(point), False) >= 0 for hull in hull_list_sanjing):
            return

        # 残晶判定
        self._judge_canjing(obj, rect, area_rect, area_contour, avg_area, avg_contour_area)

        # 双胞判定
        self._judge_double_rect(obj, rect, area_rect, avg_area)

        # 有效轮廓筛选
        if area_rect < avg_area * 0.2 or area_rect > avg_area * 10:
            return

        self.contours_list.append(obj)
        self._update_rect_avg(rect, ang)

        # 提取中心坐标
        if 0.8 * avg_area < area_rect < 2.1 * avg_area:
            self.centroids.append((rect[0][0], rect[0][1]))

    def _judge_canjing(
        self,
        obj: np.ndarray,
        rect: Tuple[Tuple[float, float], Tuple[float, float], float],
        area_rect: float,
        area_contour: float,
        avg_area: float,
        avg_contour_area: float
    ) -> None:
        """判定残晶异常"""
        (x, y), (w, h), _ = rect
        # 面积范围过滤
        if not (0.25 * avg_contour_area < area_contour < 0.91 * avg_contour_area or
                0.25 * avg_area < area_rect < 0.88 * avg_area) or w * h <= 305:
            return

        # 小面积残晶直接标记
        if area_rect < 0.55 * avg_area and avg_area > 2500:
            self.ng_canjing.append([x, y])
            return

        # 边界过滤
        if x < CVConfig.BORDER_FILTER or y < CVConfig.BORDER_FILTER or \
            x + w > self.th2.shape[1] - CVConfig.BORDER_FILTER or \
            y + h > self.th2.shape[0] - CVConfig.BORDER_FILTER:
            return

        # 残晶判定逻辑
        cont_big, is_nofill = judge_canjing(self.imgGray, obj, self.thresh_sechano, id(obj))

        if avg_area > 500:
            if max(self.rect_avg_x, self.rect_avg_y)/min(self.rect_avg_x, self.rect_avg_y)>2.1:
                thresh_temp = 0.12
                thresh_temp_small = 0.05
            else:
                thresh_temp = 0.04
                thresh_temp_small = 0

            if is_nofill and (0.25+thresh_temp_small) * avg_area < cont_big < avg_area * (CVConfig.CANJING_RATIO-thresh_temp):
                print('1')
                print(cont_big/avg_area)
                self.ng_canjing.append([x, y])
        elif avg_area>400:
            if max(self.rect_avg_x, self.rect_avg_y)/min(self.rect_avg_x, self.rect_avg_y)>2.3:
                thresh_temp = 0.12
            else:
                thresh_temp = 0.04
            if is_nofill and 0.25 * avg_area < cont_big < avg_area * (CVConfig.CANJING_RATIO-thresh_temp):
                print('12')
                self.ng_canjing.append([x, y])
        elif is_nofill and 0.25 * avg_area < cont_big < 0.86 * avg_area:
            self.ng_canjing.append([x, y])
            print('2')

    def _judge_double_rect(
        self,
        obj: np.ndarray,
        rect: Tuple[Tuple[float, float], Tuple[float, float], float],
        area_rect: float,
        avg_area: float
    ) -> None:
        """判定双胞异常"""
        if not (3 * avg_area < area_rect < 9 * avg_area):
            return

        x, y, w, h = cv2.boundingRect(obj)
        img_roi = self.imgGray[y:y + h, x:x + w]
        _, th2_roi = cv2.threshold(img_roi, 50, 255, cv2.THRESH_BINARY_INV)

        # 白色像素占比判定
        white_count = np.sum(th2_roi == 255)
        if white_count > w * h * 0.8 and white_count > 2 * avg_area:
            self.contour_double_rect.append((x, y, w, h))

    def _update_rect_avg(self, rect: Tuple[Tuple[float, float], Tuple[float, float], float], ang: float) -> None:
        """更新矩形平均尺寸"""
        (w, h) = rect[1]
        if abs(ang) > 45:
            self.rect_avg_x += h
            self.rect_avg_y += w
        else:
            self.rect_avg_x += w
            self.rect_avg_y += h

    def get_contours(self) -> bool:
        """
        提取并分析图像轮廓
        Returns:
            是否成功提取轮廓
        """
        if self.th2 is None:
            return False

        # 提取原始轮廓
        contours, _ = cv2.findContours(self.th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        self.img_zero_all = np.zeros(self.th2.shape, dtype=np.uint8)
        cv2.fillPoly(self.img_zero_all, contours, 255)

        # 过滤无效轮廓
        valid_contours, area_list, contour_area_list = self._filter_contours(contours)
        if not valid_contours:
            return False

        # 计算轮廓统计特征
        avg_area, self.avg_contourArea = self._calculate_contour_stats(area_list, contour_area_list)

        # 生成散晶过滤凸包
        hull_list_sanjing = self._generate_sanjing_hull()

        # 处理每个有效轮廓
        for obj in valid_contours:
            self._process_single_contour(obj, avg_area, self.avg_contourArea, hull_list_sanjing)

        # 计算平均矩形尺寸
        contour_count = len(self.contours_list) + 1e-6  # 避免除零
        self.rect_avg_x /= contour_count
        self.rect_avg_y /= contour_count

        logger = get_logger()
        logger.write_log.info(
            f"矩形的宽和高的平均值：{self.img_name}宽：{self.rect_avg_x}， 高：{self.rect_avg_y}"
        )

        return True

    def _generate_sanjing_hull(self) -> List[np.ndarray]:
        """生成散晶过滤凸包"""
        ret2, th2_b = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours_b, _ = cv2.findContours(th2_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        hull_list = []
        for contour in contours_b:
            if cv2.contourArea(contour) >= 10 * self.avg_contourArea:
                hull_list.append(cv2.convexHull(contour))

        return hull_list

    # ==================== 间距分析 ====================
    def _calculate_avg_distance(self) -> None:
        """计算X/Y方向平均间距"""
        coords = np.array(self.centroids)
        tree = cKDTree(coords)

        dist_sum_x, dist_sum_y = 0.0, 0.0
        dist_count_x, dist_count_y = 0, 0

        for coord in coords:
            dist, ind = tree.query(coord, 18)
            # X方向最近邻
            _, dist_x = get_min_distance(ind, coords, 1, [self.rect_avg_x, self.rect_avg_y])
            if dist_x is not None:
                dist_sum_x += dist_x
                dist_count_x += 1
            # Y方向最近邻
            _, dist_y = get_min_distance(ind, coords, 0, [self.rect_avg_x, self.rect_avg_y])
            if dist_y is not None:
                dist_sum_y += dist_y
                dist_count_y += 1

        # 计算平均值
        self.average_distance_x = dist_sum_x / dist_count_x if dist_count_x > 0 else self.rect_avg_x * 1.8
        self.average_distance_y = dist_sum_y / dist_count_y if dist_count_y > 0 else self.rect_avg_y * 1.8

        logger = get_logger()
        logger.write_log.info(
            f"矩形的x和y方向间距的平均值：{self.img_name}宽：{self.average_distance_x}， 高：{self.average_distance_y}"
        )

    def _calculate_distance_thresholds(self) -> Tuple[float, float, float, float]:
        """计算间距异常阈值"""
        diff_x = self.average_distance_x - self.rect_avg_x
        diff_y = self.average_distance_y - self.rect_avg_y

        # 小间距阈值（过近）
        dis_x = self._get_distance_threshold(diff_x, self.chip_num)
        dis_y = self._get_distance_threshold(diff_y, self.chip_num)

        # 大间距阈值（过远）
        dis_x_big = self._get_big_distance_threshold(diff_x, self.chip_num)
        dis_y_big = self._get_big_distance_threshold(diff_y, self.chip_num)

        return dis_x, dis_y, dis_x_big, dis_y_big

    def _get_distance_threshold(self, diff: float, chip_num: int) -> float:
        """获取间距过近阈值"""
        if chip_num > 3000:
            if diff < 8:
                return (self.thresh_crowd - 0.2) * diff
            elif 8 <= diff < 10.8:
                return (self.thresh_crowd + 0.01) * diff
            elif 10.8 <= diff < 14.1:
                return (self.thresh_crowd + 0.2) * diff
            else:
                return self.thresh_crowd * diff
        else:
            if diff < 8:
                return (self.thresh_crowd - 0.2) * diff
            elif diff < 10.8:
                return (self.thresh_crowd + 0.01) * diff
            elif 10.8 <= diff < 14.1:
                return (self.thresh_crowd + 0.2) * diff
            else:
                return (self.thresh_crowd + 0.00025) * diff

    def _get_big_distance_threshold(self, diff: float, chip_num: int) -> float:
        """获取间距过远阈值"""
        if chip_num > 5000:
            if diff < 10.8:
                return diff * 1.7
            elif 10.8 <= diff < 15:
                return diff * 1.6
            else:
                return diff * 1.5
        else:
            if diff < 10.8:
                return diff * 2.2 if 'x' in str(diff) else diff * 1.8
            elif 10.8 <= diff < 14.1:
                return diff * 1.5
            else:
                return diff * 2.0 if 'x' in str(diff) else diff * 1.7

    def _detect_crowd_abnormal(self, dis_x: float, dis_y: float, dis_x_big: float, dis_y_big: float) -> None:
        """检测间距异常"""
        coords = np.array(self.centroids)
        tree = cKDTree(coords)

        for coord in coords:
            dist, ind = tree.query(coord, 18)
            # X方向检测
            self._detect_direction_crowd(
                ind, coords, dist, 1, dis_x, dis_x_big, self.rect_avg_x, self.average_distance_x
            )
            # Y方向检测
            self._detect_direction_crowd(
                ind, coords, dist, 0, dis_y, dis_y_big, self.rect_avg_y, self.average_distance_y
            )

    def _detect_direction_crowd(
        self,
        ind: np.ndarray,
        coords: np.ndarray,
        dist: np.ndarray,
        direction: int,
        dis_thresh: float,
        dis_big_thresh: float,
        rect_size: float,
        avg_distance: float
    ) -> None:
        """检测指定方向的间距异常"""
        dis_rect = [self.average_distance_x, self.average_distance_y]
        points = get_min_distance_direction_mp(ind, coords, direction, dis_rect, dist)

        for i in range(0, len(points), 2):
            point = points[i]
            distance = points[i + 1] if i + 1 < len(points) else None

            if point is None or distance is None:
                continue

            # 过近异常
            if abs(distance - rect_size) < dis_thresh and distance - rect_size > 0:
                self.ng_crowd.append(point)
            # 过远异常
            elif dis_big_thresh < (distance - rect_size) < (avg_distance - rect_size) * 5:
                self.ng_crowd.append(point)

    def get_space(self) -> None:
        """分析芯粒间距，检测间距异常"""
        if self.chip_type[:-1] == 'GFB0F19' or not self.centroids:
            return

        # 计算平均间距
        self._calculate_avg_distance()

        # 计算间距阈值
        dis_x, dis_y, dis_x_big, dis_y_big = self._calculate_distance_thresholds()

        # 检测间距异常
        self._detect_crowd_abnormal(dis_x, dis_y, dis_x_big, dis_y_big)

    # ==================== 散晶检测 ====================
    def _preprocess_white_size(self) -> np.ndarray:
        """预处理白区图像"""
        ret2, img = cv2.threshold(self.imgGray, 40, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        max_rect = max(int(self.rect_avg_x), int(self.rect_avg_y)) + 1
        kernel = np.ones((max_rect, max_rect), np.uint8)

        # 闭运算 + 膨胀
        img_processed = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        img_processed = cv2.dilate(img_processed, kernel, iterations=1)

        return img_processed

    def _generate_black_mask(self) -> np.ndarray:
        """生成散晶检测掩码"""
        # 生成全轮廓掩码
        ret2, th2 = cv2.threshold(self.imgGray, 40, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        img_zero_all = np.zeros(th2.shape, dtype=np.uint8)
        cv2.fillPoly(img_zero_all, contours, 255)

        # 计算膨胀核尺寸
        if self.average_distance_y > self.average_distance_x:
            ts_a = (self.average_distance_x - self.rect_avg_x) / 2 + self.rect_avg_x + 2
            ts_b = (self.average_distance_y - self.rect_avg_y) / 2 + self.rect_avg_y + 1
        else:
            ts_a = (self.average_distance_x - self.rect_avg_x) / 2 + self.rect_avg_x + 2
            ts_b = (self.average_distance_y - self.rect_avg_y) / 2 + self.rect_avg_y + 2

        kernel = np.ones((int(ts_a), int(ts_b)), np.uint8)
        img_zero_only = cv2.dilate(img_zero_all, kernel, iterations=1)

        # 提取大轮廓
        contours_big, _ = cv2.findContours(img_zero_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        big_contours = [obj for obj in contours_big if cv2.contourArea(obj) >= self.rect_avg_x * self.rect_avg_y * 50]

        img_zero_only = np.zeros(th2.shape, dtype=np.uint8)
        cv2.fillPoly(img_zero_only, big_contours, 255)

        # 生成黑色掩码（散晶区域）
        return cv2.threshold(self.img_zero_all - self.img_whitesize, 200, 255, cv2.THRESH_BINARY)[1]

    def _detect_sanjing(self, black_mask: np.ndarray) -> None:
        """检测散晶异常"""
        contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        for obj in contours:
            (x, y), (w, h), _ = cv2.minAreaRect(obj)
            area_rect = w * h

            # 尺寸过滤
            if (area_rect > self.rect_avg_x * self.rect_avg_y * 10 or
                max(w, h) < 0.8 * max(self.rect_avg_x, self.rect_avg_y)):
                continue

            # 边界过滤
            if (x < 500 or y < 500 or
                x + w > self.th2.shape[1] - 500 or
                y + h > self.th2.shape[0] - 500):
                continue

            # 散晶判定
            if judge_value_ratio(self.imgGray, obj, self.thresh_sanjing, max(100, self.rect_avg_y * self.rect_avg_x)):
                self.ng_sanjing.append((x, y))

    def get_sanjing(self) -> None:
        """检测散晶异常"""
        try:
            self.img_whitesize = self._preprocess_white_size()
            black_mask = self._generate_black_mask()
            self._detect_sanjing(black_mask)
        except Exception as e:
            logger = get_logger()
            logger.write_log.error(f"散晶检测失败：{self.img_name}，错误：{str(e)}")

    # ==================== 空洞/整行缺失检测 ====================
    def _generate_contour_mask(self) -> np.ndarray:
        """生成轮廓掩码"""
        cv2.imwrite(r'D:\aoyang\test_img\noline_th2.jpg', self.th2)
        mask = np.zeros(self.th2.shape, dtype=np.uint8)
        cv2.fillPoly(mask, self.contours_list, 255)
        cv2.imwrite(r'D:\aoyang\test_img\noline_mask.jpg', mask)

        return mask

    def _calculate_hollow_ratio(self, mask: np.ndarray, mask_big: np.ndarray) -> float:
        """计算空洞占比"""
        # 计算白色像素数
        num_white_mask = np.sum(mask == 255)
        num_white_big = np.sum(mask_big == 255)

        if num_white_mask == 0:
            return 1.0

        return num_white_big / num_white_mask

    def _judge_hollow_abnormal(self, ratio: float) -> None:
        """判定空洞异常"""
        logger = get_logger()

        # 整行缺失判定
        if len(self.area_big_list) > 1 and self.chip_num > 3000:
            print('noline 1')
            self.ng_noline = True
            logger.write_log.info(f"整行或整列异常：{self.img_name}分割个数：{len(self.area_big_list)}")

        # 空洞异常判定
        if self.chip_num > 5000 and ratio < self.thresh_hollow - 0.2:
            self.ng_hollow = True
            logger.write_log.info(f"空洞异常：{self.img_name}占比为：{ratio}")
        elif 1000 < self.chip_num < 2000 and ratio < self.thresh_hollow - 0.4:
            self.ng_hollow = True
            logger.write_log.info(f"空洞异常：{self.img_name}占比为：{ratio}")
        elif 2000 <= self.chip_num <= 5000 and ratio < self.thresh_hollow - 0.1:
            self.ng_hollow = True
            logger.write_log.info(f"空洞异常：{self.img_name}占比为：{ratio}")

    def get_hollow(self) -> None:
        """检测空洞和整行缺失异常"""
        self.ng_hollow = False
        self.ng_noline = False

        # 生成轮廓掩码
        mask = self._generate_contour_mask()

        # 计算膨胀核尺寸
        try:
            diff_x = max(8, self.average_distance_x - self.rect_avg_x)
            diff_y = max(8, self.average_distance_y - self.rect_avg_y)
        except:
            self.average_distance_x = self.rect_avg_x * 1.8
            self.average_distance_y = self.rect_avg_y * 1.8
            diff_x = max(8, self.average_distance_x - self.rect_avg_x)
            diff_y = max(8, self.average_distance_y - self.rect_avg_y)

        kernel_size = (int(diff_x) * 2 + 5, int(diff_y) * 2 + 5)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        mask_big = cv2.dilate(mask, kernel, iterations=1)
        cv2.imwrite(r'D:\aoyang\test_img\noline.jpg', mask_big)
        # 提取大轮廓
        contours, _ = cv2.findContours(mask_big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        self.area_big_list = []
        hull_list = []

        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)

            # 过滤小轮廓
            if area < self.imgGray.shape[1] * 0.002 * self.imgGray.shape[0]:
                continue

            # 边界过滤
            if not (x < 50 or y < 50 or y + h > mask_big.shape[0] - 50 or x + w > mask_big.shape[1] - 50):
                self.area_big_list.append(area)

            hull_list.append(cv2.convexHull(contour))

        # 形态学处理
        max_len = int(max(self.rect_avg_x, self.rect_avg_y) * 3)
        kernel_square = np.ones((max_len, max_len), np.uint8)
        mask_processed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_square)
        mask_processed = cv2.morphologyEx(mask_processed, cv2.MORPH_OPEN, kernel_square)
        mask_processed = cv2.threshold(mask_processed, 200, 255, cv2.THRESH_BINARY)[1]

        # 凸包处理
        hull_mask = np.zeros(mask_processed.shape, dtype=np.uint8)
        cv2.fillPoly(hull_mask, hull_list, 255)
        hull_mask = cv2.morphologyEx(hull_mask, cv2.MORPH_CLOSE, kernel_square)

        # 计算空洞占比
        ratio = self._calculate_hollow_ratio(hull_mask, mask_big)

        # 判定异常
        self._judge_hollow_abnormal(ratio)

        # 预处理芯粒区检测图像
        self.th2_forchip = cv2.copyMakeBorder(mask_processed, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=[0])
        self.contours_chip, _ = cv2.findContours(self.th2_forchip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # ==================== 芯粒区处理 ====================
    def get_chip_method(self) -> None:
        """确定芯粒区坐标范围"""
        self.x_got, self.y_got = 100000, 100000
        self.w_got, self.h_got = 0, 0
        img_shape = self.th2_forchip.shape

        for contour in self.contours_chip:
            x, y, w, h = cv2.boundingRect(contour)

            # 边界过滤
            if x < 50 or y < 50 or x + w > img_shape[1] - 50 or y + h > img_shape[0] - 50:
                continue

            # 凸包过滤
            if any(cv2.pointPolygonTest(hull, (x, y), False) != -1 for hull in self.hull_list_sanjing):
                continue

            # 更新边界
            self.x_got = min(x, self.x_got)
            self.y_got = min(y, self.y_got)
            self.w_got = max(self.w_got, w)
            self.h_got = max(self.h_got, h)

        # 边界修正
        if self.x_got == 100000:
            self.x_got = 0
            self.y_got = 0
            self.right = self.imgGray.shape[1]
            self.down = self.imgGray.shape[0]
        else:
            self.x_got = max(0, self.x_got - CVConfig.CHIP_AREA_EXTEND)
            self.y_got = max(0, self.y_got - CVConfig.CHIP_AREA_EXTEND)
            self.right = min(self.x_got + self.w_got + CVConfig.CHIP_AREA_EXTEND, self.imgGray.shape[1])
            self.down = min(self.y_got + self.h_got + CVConfig.CHIP_AREA_EXTEND, self.imgGray.shape[0])

        # 提取芯粒区图像
        self.imgchip = self.imgGray[self.y_got:self.down, self.x_got:self.right]

    def get_inchip(self) -> None:
        """过滤芯粒区外的异常点"""

        # 定义过滤函数
        def filter_points(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
            return [
                (x, y) for x, y in points
                if self.x_got < x < self.right and self.y_got < y < self.down
            ]

        # 过滤各类异常点
        self.ng_ang = filter_points(self.ng_ang)
        self.ng_crowd = filter_points(self.ng_crowd)
        self.ng_miss = filter_points(self.ng_miss)
        self.ng_secha = filter_points(self.ng_secha)
        self.ng_canjing = filter_points(self.ng_canjing)

        # 过滤双胞轮廓
        self.contour_double_rect = [
            rect for rect in self.contour_double_rect
            if not any(cv2.pointPolygonTest(hull, (rect[0] + rect[2] / 2, rect[1] + rect[3] / 2), False) >= 0
                       for hull in self.hull_list_sanjing)
        ]

        # 小批量芯粒特殊处理
        if self.chip_num < 200:
            self.ng_miss = []
            self.ng_secha = []
            self.ng_canjing = []
            self.contour_double_rect = []

    # ==================== 凸包过滤 ====================
    def _generate_whiteside_hull(self) -> None:
        """生成白边过滤凸包"""
        ret2, th2 = cv2.threshold(self.imgGray, 225, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        self.hull_list_whiteside = []
        max_area = 0

        for contour in contours:
            area = cv2.contourArea(contour)
            max_area = max(area, max_area)
            if area >= 500 * self.rect_avg_x * self.rect_avg_y:
                self.hull_list_whiteside.append(contour)

    def _filter_by_hull(self, points: List[Tuple[float, float]], hull_list: List[np.ndarray]) -> List[
        Tuple[float, float]]:
        """通过凸包过滤点"""
        filtered = []
        for point in points:
            if not any(cv2.pointPolygonTest(hull, tuple(point), False) >= 0 for hull in hull_list):
                filtered.append(point)
        return filtered

    def _detect_large_chip_canjing(self) -> None:
        """检测大尺寸芯粒的残晶"""
        if self.rect_avg_x * self.rect_avg_y <= 2500:
            return

        # 二值化处理
        ret2, th2_otsu = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th2_otsu = cv2.bitwise_not(th2_otsu)

        # 腐蚀操作
        kernel_size = (int(self.rect_avg_x * 0.2), int(self.rect_avg_y * 0.2))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        th2_otsu = cv2.erode(th2_otsu, kernel, iterations=1)

        # 残晶区域提取
        th2_canjing = th2_otsu - self.th2
        th2_canjing = cv2.threshold(th2_canjing, 240, 255, cv2.THRESH_BINARY)[1]

        # 检测残晶轮廓
        contours, _ = cv2.findContours(th2_canjing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        thresh_val = 3

        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)

            # 像素占比过滤
            roi = th2_canjing[max(0, y - thresh_val):y + h + thresh_val, max(0, x - thresh_val):x + w + thresh_val]
            white_count = np.sum(roi > 230)

            if white_count < self.rect_avg_x * self.rect_avg_y * 0.7:
                continue

            # 中心坐标
            (cx, cy), (w_rect, h_rect), _ = cv2.minAreaRect(contour)

            # 尺寸过滤
            if (cx > self.rect_avg_x * 0.85 and cy > self.rect_avg_y * 0.85 and
                area > self.rect_avg_x * self.rect_avg_y * 0.7):
                # 凸包过滤
                if not any(cv2.pointPolygonTest(hull, (int(cx), int(cy)), False) >= 0
                           for hull in self.hull_list_whiteside):
                    self.ng_canjing.append((cx, cy))

    def point_in_convex_hull(self) -> None:
        """通过凸包过滤异常点，排除标签区等干扰"""
        # 生成白边凸包
        self._generate_whiteside_hull()

        # 检测大尺寸芯粒残晶
        self._detect_large_chip_canjing()

        # 生成散晶凸包
        ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        self.hull_list_sanjing = [
            cv2.convexHull(contour) for contour in contours
            if cv2.contourArea(contour) >= 10 * self.rect_avg_x * self.rect_avg_y
        ]

        # 过滤各类异常点
        self.ng_sanjing = self._filter_by_hull(self.ng_sanjing, self.hull_list_sanjing)
        self.ng_canjing = self._filter_by_hull(self.ng_canjing, self.hull_list_sanjing)
        self.ng_crowd = self._filter_by_hull(self.ng_crowd, self.hull_list_sanjing)

        # 大量间距异常时重置标记
        if len(self.ng_crowd) > 500:
            self.ng_hollow = False
            self.ng_noline = False
            self.ng_crowd = []

    def point_in_convex_hull_yolo(self, point_dict: Dict[str, List[Tuple[int, int]]]) -> Dict[
        str, List[Tuple[int, int]]]:
        """
        过滤YOLO检测结果中的异常点
        Args:
            point_dict: YOLO检测结果字典
        Returns:
            过滤后的检测结果
        """
        # 生成散晶凸包
        ret2, th2 = cv2.threshold(self.imgGray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        self.hull_list_sanjing = [
            cv2.convexHull(contour) for contour in contours
            if cv2.contourArea(contour) >= 5 * self.rect_avg_x * self.rect_avg_y
        ]

        # 过滤每个类型的点
        filtered_dict = {}
        for key, points in point_dict.items():
            if key == 'sj':
                continue

            filtered_points = []
            for (x, y) in points:
                # 转换坐标
                point = (x + self.x_got, y + self.y_got)
                # 凸包过滤
                if not any(cv2.pointPolygonTest(hull, point, False) >= 0 for hull in self.hull_list_sanjing):
                    filtered_points.append((x, y))

            if filtered_points:
                filtered_dict[key] = filtered_points

        return filtered_dict


# ==================== 测试代码 ====================
def test_cv_result():
    """测试CVRESULT类"""
    img_path = r'Z:\5'
    img_namelist = [f for f in os.listdir(img_path) if f.lower().endswith('.png')]

    for img_name in img_namelist:
        temp_path = os.path.join(img_path, img_name)
        start_time = time.time()

        # 初始化配置
        info_dic = {
            '歪斜': [2, 0],
            '间距异常': [0.5, 0],
            '空洞占比': 90 * 0.01
        }
        img_name_total = f"{img_name.split('.')[0]}_xxxxxx_5000.jpg"

        # 初始化检测类
        cv_method = CVRESULT(temp_path, img_name_total, info_dic)
        cv_method.get_th2img(3)

        # 执行检测流程
        cv_method.get_contours()
        cv_method.get_space()
        cv_method.get_sanjing()
        cv_method.get_hollow()
        cv_method.point_in_convex_hull()
        cv_method.get_chip_method()
        cv_method.get_inchip()

        # 输出结果
        print(f"\n===== {img_name} =====")
        print(f"总耗时: {time.time() - start_time:.2f}s")
        print(f"空洞异常: {cv_method.ng_hollow}")
        print(f"整行缺失: {cv_method.ng_noline}")
        print(f"散晶数量: {len(cv_method.ng_sanjing)}")
        print(f"残晶数量: {len(cv_method.ng_canjing)}")
        print(f"间距异常数量: {len(cv_method.ng_crowd)}")

        # 绘制结果
        img_draw = cv2.imread(temp_path)
        for point in cv_method.ng_canjing:
            cv2.circle(img_draw, (int(point[0]), int(point[1])), 15, (0, 255, 0), -1)
        cv2.imwrite(r'D:\aoyang\test_img\2ng_crowda.jpg', img_draw)

        if cv_method.imgchip is not None:
            cv2.imwrite(r'D:\aoyang\code_my\chip_area.jpg', cv_method.imgchip)

def test_cv_result_one(temp_path):
    """测试CVRESULT类"""
    # img_path = r'Z:\5'
    # img_namelist = [f for f in os.listdir(img_path) if f.lower().endswith('.png')]

    if True:
        start_time = time.time()

        # 初始化配置
        info_dic = {
            '歪斜': [2, 0],
            '间距异常': [0.5, 0],
            '空洞占比': 90 * 0.01
        }
        img_name_total =os.path.basename(temp_path)

        # 初始化检测类
        cv_method = CVRESULT(temp_path, img_name_total, info_dic)
        cv_method.get_th2img(3)

        # 执行检测流程
        cv_method.get_contours()
        cv_method.get_space()
        cv_method.get_sanjing()
        cv_method.get_hollow()
        cv_method.point_in_convex_hull()
        cv_method.get_chip_method()
        cv_method.get_inchip()

        # 输出结果
        # print(f"\n===== {img_name} =====")
        print(f"总耗时: {time.time() - start_time:.2f}s")
        print(f"空洞异常: {cv_method.ng_hollow}")
        print(f"整行缺失: {cv_method.ng_noline}")
        print(f"散晶数量: {len(cv_method.ng_sanjing)}")
        print(f"残晶数量: {len(cv_method.ng_canjing)}")
        print(f"间距异常数量: {len(cv_method.ng_crowd)}")
        # if len(cv_method.ng_canjing):
        #     return True
        # else:
        #     return False

        # 绘制结果
        img_draw = cv2.imread(temp_path)
        for point in cv_method.ng_canjing:
            cv2.circle(img_draw, (int(point[0]), int(point[1])), 30, (0, 255, 0), -1)
        cv2.imwrite(r'D:\aoyang\test_img\2ng_crowda.jpg', img_draw)

        # if cv_method.imgchip is not None:
        #     cv2.imwrite(r'D:\aoyang\code_my\chip_area.jpg', cv_method.imgchip)


if __name__ == '__main__':
    # test_cv_result()
    temp_path = r'E:\srcimg\B066J40002FL6_17ABH_36400.JPG'
    temp_path = r'D:\B01622A026GD9_TG10B_4232.jpeg'

    test_cv_result_one(temp_path)
if __name__ == '__main_a_':
    # test_cv_result()
    src_path = r'E:\result\20251209'
    dst_path = r'E:\srcimg'
    img_list_src = os.listdir(src_path)
    img_list_dst = os.listdir(dst_path)
    for img_name in img_list_src:
        img_got = ''
        img_name = img_name.split('.')[0]
        for img_dst in img_list_dst:
            if img_name in img_dst:
                img_got = img_dst
                break
        temp_path = os.path.join(dst_path, img_got)
        if test_cv_result_one(temp_path):
            print(temp_path)
