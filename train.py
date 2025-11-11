import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('E:/fwq/YOLOv11-RGBT-master/ultralytics/cfg/models/12/yolo12.yaml')

    # model = YOLO('D:/yolov11_result/runs/one/M3FD82/yolo11n(RGB)-300-16/weights/last.pt')
    # model.load('yolov8n.pt') # loading pretrain weights
    model.train(data=R'E:/fwq/YOLOv11-RGBT-master/ultralytics/cfg/datasets/one_M3FD.yaml',
                cache=False,
                imgsz=640,
                epochs=300,
                batch=16,
                close_mosaic=5,
                workers=4,
                device='0',
                optimizer='SGD',  # using SGD
                patience=100,  # 若在15轮均无精度提升  则早停
                # resume="True",   #训练中断时 设置resume为True 将yolo 配置文件换为该轮的best.pt 再次训练即可  last.pt path
                # resume='', # last.pt path
                # amp=False, # close amp
                # fraction=0.2,
                use_simotm="RGB",
                channels=3,
                # project='runs/one/M3FD',
                project='D:/yolov11_result/runs/one/M3FD82',
                name='yolo12——IR',
             )