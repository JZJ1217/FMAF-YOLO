import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO(R"D:/yolov11_result/runs/two/M3FD82/P2-Fusion234+Dysample_CA234（加残差）/weights/best.pt") # select your model.pt path
    model.predict(source=r"E:/fwq/YOLOv11-RGBT-master/data/M3FD82/images/visible/train/00388.png",
                  imgsz=640,
                  project='runs/detect/M3FD82',
                  name='00388',
                  show=False,
                  save_frames=True,
                  use_simotm="RGBT",
                  channels=4,
                  save=True,
                  # conf=0.2,
                  visualize=True # visualize model features maps
                )

