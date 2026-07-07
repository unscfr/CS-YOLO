import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"D:\YOLO\ultralytics\models\yolo\detect\runs\train\hazydet-FL-EIoU-yolo11n-5c4c-carafee-SSS-800-0.74459-0.53118\weights\best.pt")
    model.val(#data=r'D:\YOLO\ultralytics\cfg\datasets\VisDrone.yaml',
              data=r'D:\YOLO\ultralytics\cfg\datasets\hazydet.yaml',
              split='val',
              imgsz=640,
              batch=1,
              project='FPS',
              name='hazydet-fleiou-yolo11n-5c4c-carafe-SSS',
              )