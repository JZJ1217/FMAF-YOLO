# import warnings
# warnings.filterwarnings('ignore')
# from ultralytics import YOLO
#
# # onnx onnxsim onnxruntime onnxruntime-gpu
#
# # 导出参数官方详解链接：https://docs.ultralytics.com/modes/export/#usage-examples
#
# if __name__ == '__main__':
#     model = YOLO('yolov8n.pt')
#     model.export(format='onnx', simplify=True, opset=13)

# from torchinfo import summary
# from ultralytics import YOLO
#
# # 加载你的自定义模型（假设路径为yolo11.yaml）
# model = YOLO('E:/fwq/YOLOv11-RGBT-master/ultralytics/cfg/models/11-RGBT/.yaml')
#
# # 打印结构信息（batch_size=1, 输入大小为4通道640x640）
# summary(model.model, input_size=(16, 4, 640, 640))

#------------https://blog.csdn.net/StopAndGoyyy/article/details/143169639-------------
from ultralytics import YOLO

# Load a model
model = YOLO("yolo11n.pt")  # load an official model
# model = YOLO("path/to/best.pt")  # load a custom trained model

# Export the model
model.export(format="onnx")
