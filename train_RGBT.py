import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11-RGBT/P2-Fusion234+Dysample_CA234.yaml')
    model.train(data=R'.../ultralytics/cfg/datasets/M3FD.yaml',
                cache=False,
                imgsz=640,
                epochs=300,
                batch=16,
                close_mosaic=0,
                workers=4,
                device='0',
                lr0=0.01,
                patience=100,
                optimizer='SGD',
                resume="True",
                use_simotm="RGBT",
                channels=4,
                project='result',
              )





