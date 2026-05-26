
#导入需要的库
import os
import sys
import time
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.backends.cudnn as cudnn
# TODO 设置当前的工作路径：

#初始化目录
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # 定义YOLOv5的根目录
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # 将YOLOv5的根目录添加到环境变量中（程序结束后删除）
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS,  LoadStreams
from utils.general import (LOGGER, check_file, check_img_size, check_imshow, check_requirements, colorstr,
                           increment_path, non_max_suppression, print_args, scale_boxes, strip_optimizer, xyxy2xywh)
from utils.plots import Annotator, colors, save_one_box
from utils.torch_utils import select_device, time_sync

#导入letterbox
from utils.augmentations import Albumentations, augment_hsv, copy_paste, letterbox, mixup, random_perspective

# TODO
weights=r"D:\aoyang\aoyang_method\methods\yolo\utils\weights\ybdbest1018.pt" # 权重文件地址   .pt文件
weights=r"D:\zjc\wpp\yolov5-master\runs\train\exp10\weights\best.pt" # 权重文件地址   .pt文件
weights=r"D:\zjc\wpp\yolov5-master\runs\train\exp25\weights\best.pt" # 权重文件地址   .pt文件
# weights=r"D:\zjc\wpp\yolov5-master\runs\train\exp6\weights\best.pt" # 权重文件地址   .pt文件
# weights=r"D:\aoyang\aoyang_method\methods\yolo\utils\weights\ybd1012.pt" # 权重文件地址   .pt文件
weights = r'D:\aoyang\aoyang_utils\weights\bestyou1208.pt'
# weights = r'D:\aoyang\aoyang_utils\weights\bestyou1206.pt'
weights = r'D:\aoyang\aoyang_utils\weights\lastyou_0309.pt'
weights = r'D:\aoyang\aoyang_utils\weights\last_0423.pt'
weights = r'D:\aoyang\aoyang_utils\weights\last_windows_compatible.pt'
# weights = ''
source=ROOT /'data/images/'  # 测试数据文件(图片或视频)的保存路径
data=ROOT / 'data/coco128.yaml'  # 标签文件地址   .yaml文件

imgsz=(640, 640)
conf_thres=0.3  # object置信度阈值 默认0.35  用在nms中
iou_thres=0.4  # 做nms的iou阈值 默认0.4   用在nms中
max_det=300  # 每张图片最多的目标数量  用在nms中
device='0'  # 设置代码执行的设备 cuda device, i.e. 0 or 0,1,2,3 or cpu
classes=None  # 在nms中是否是只保留某些特定的类 默认是None 就是所有类只要满足条件都可以保留 --class 0, or --class 0 2 3
agnostic_nms=False  # 进行nms是否也除去不同类别之间的框 默认False
augment=False  # 预测是否也要采用数据增强 TTA 默认False
visualize=False  # 特征图可视化 默认FALSE
half=False  # 是否使用半精度 Float16 推理 可以缩短推理时间 但是默认是False
dnn=False  # 使用OpenCV DNN进行ONNX推理


# # 获取设备
device = select_device(device)

# 载入模型
model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data)


stride, names, pt, jit, onnx, engine = model.stride, model.names, model.pt, model.jit, model.onnx, model.engine
imgsz = check_img_size(imgsz, s=stride)  # 检查图片尺寸

# Half
# 使用半精度 Float16 推理
half &= (pt or jit or onnx or engine) and device.type != 'cpu'  # FP16 supported on limited backends with CUDA
if pt or jit:
    model.model.half() if half else model.model.float()
#

def detect_chip(img):

    starttimetime = time.time()
    # Dataloader
    # 载入数据
    # dataset = LoadImages_hui(source='a.jpg', img=img , img_size=imgsz, stride=stride, auto=pt)

    # Run inference
    # 开始预测
    # model.warmup(imgsz=(1, 3, *imgsz), half=half)  # warmup
    dt, seen = [0.0, 0.0, 0.0], 0

    #对图片进行处理
    im0 = img
    # Padded resize
    im = letterbox(im0, imgsz, stride, auto=False)[0]
    # Convert
    im = im.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
    im = np.ascontiguousarray(im)
    t1 = time_sync()
    im = torch.from_numpy(im).to(device)
    im = im.half() if half else im.float()  # uint8 to fp16/32
    im /= 255  # 0 - 255 to 0.0 - 1.0
    if len(im.shape) == 3:
        im = im[None]  # expand for batch dim
    t2 = time_sync()
    dt[0] += t2 - t1

    # Inference
    # 预测
    pred = model(im, augment=augment, visualize=visualize)
    t3 = time_sync()
    dt[1] += t3 - t2

    # NMS
    pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)
    dt[2] += time_sync() - t3

    #用于存放结果
    detections=[]

    # Process predictions
    for i, det in enumerate(pred):  # per image 每张图片
        seen += 1
        # im0 = im0s.copy()
        if len(det):
            # Rescale boxes from img_size to im0 size
            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
            # Write results
            # 写入结果
            for *xyxy, conf, cls in reversed(det):
                try:
                    xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4))).view(-1).tolist()
                    xywh = [round(x) for x in xywh]
                    xywh = [xywh[0] - xywh[2] // 2, xywh[1] - xywh[3] // 2, xywh[2],
                            xywh[3]]  # 检测到目标位置，格式：（left，top，w，h）

                    cls = names[int(cls)]
                    conf = float(conf)
                    detections.append({'class': cls, 'conf': conf, 'position': xywh})
                except:
                    continue
    #输出结果
    # for i in detections:
    #     print(i)

    #推测的时间
    # LOGGER.info(f'({t3 - t2:.3f}s)')
    endtimetime = time.time()
    # print(endtimetime-starttimetime)
    return detections


# if __name__ == '__main__':
#
#     path = 'C:/Users/Qioki/Desktop/val/biaotest/1-0-2-250-20-1_20230726174357_0-000025.jpg'
#     path = r'E:\result\chip_X1E0124308BY-39-07_2.tif'
#     img = cv2.imread(path)
#     strat_tm = time.time()
#     from method.cut_img import get_cut_img, get_connect_img
#     cut_imgs, _ = get_cut_img(img, cov_thre=50)
#
#     for cut_img in cut_imgs:
#         #传入一张图片
#         detect_chip(cut_img)
#     print('total_time', time.time()-strat_tm, len(cut_imgs))


