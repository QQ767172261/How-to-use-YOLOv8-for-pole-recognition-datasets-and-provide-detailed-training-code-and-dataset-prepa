![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a4d939781568429988a39ad713951046.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/10525336b08b4101ba4924569cea8313.png)
如何使用YOLOv8进行电线杆识别，并提供详细的训练代码和数据集准备步骤。假设你已经有一个包含1493张图片的数据集，并且模型已经训练了200轮。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ac9f35eb69be4506a56bf0fd497841ec.png)

项目结构
深色版本![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2606151f453f4b06b2a27a501480f71b.png)

power_pole_detection/
├── dataset/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
├── weights/
│   └── best.pt
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── utils.py
├── requirements.txt
└── README.md
1. 安装依赖
首先，确保你已经安装了必要的库。创建一个requirements.txt文件，内容如下：

深色版本
opencv-python
numpy
pillow
ultralytics
然后，使用以下命令安装依赖：

bash![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fd7b45f8ad5943a1acfc3b546bfcda2b.png)

深色版本
pip install -r requirements.txt
2. 数据集准备
确保你的数据集已经按照以下结构组织：

深色版本
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
每个文件夹中包含对应的图像文件和标签文件。确保所有图像文件都是.jpg格式，而标签文件是.txt格式（YOLO格式），并且它们的名字与对应的图像文件相同。

3. 数据集配置文件
创建一个数据集配置文件（如power_pole_dataset.yaml），该文件定义了数据集的基本信息，包括路径、类别等。示例配置如下：
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8483ef8e5a1e4750a5b609c7a748d2a0.png)

yaml
深色版本
# 训练和验证的数据集路径
train: dataset/images/train
val: dataset/images/val
test: dataset/images/test

# 标签路径
labels_train: dataset/labels/train
labels_val: dataset/labels/val
labels_test: dataset/labels/test

# 类别名称
names:
  0: power_pole

# 类别数量
nc: 1
4. 训练代码
4.1 train.py
这是训练模型的主程序文件。

python
深色版本
import subprocess

# 定义路径
dataset_config = "power_pole_dataset.yaml"
model_config = "yolov8.yaml"
pretrained_weights = "yolov8x.pt"
output_dir = "runs/detect/train/exp"

# 训练模型
train_command = [
    "python", "ultralytics/yolo/v8/detect/train.py",
    "--data", dataset_config,
    "--cfg", model_config,
    "--weights", pretrained_weights,
    "--batch-size", "16",
    "--epochs", "200"
]

subprocess.run(train_command)
5. 模型评估
训练完成后，可以通过验证集来评估模型的性能。YOLOv8提供了方便的命令来进行模型评估：

bash
深色版本
python ultralytics/yolo/v8/detect/val.py --data power_pole_dataset.yaml --weights runs/detect/train/exp/weights/best.pt
6. 模型推理
你可以使用训练好的模型进行推理，检测新的图像中的目标。示例命令如下：

bash
深色版本
python ultralytics/yolo/v8/detect/predict.py --source path/to/your/image.jpg --weights runs/detect/train/exp/weights/best.pt --conf 0.25
7. 详细代码示例（Python脚本）
7.1 predict.py
这是进行推理的脚本。

python
深色版本
import cv2
import numpy as np
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/detect/train/exp/weights/best.pt')

# 定义类别名称
class_names = ['power_pole']

# 预测图像
def predict_image(image_path):
    image = cv2.imread(image_path)
    results = model(image)
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            label = f'{class_names[cls]} {conf:.2f}'
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return image

# 主函数
if __name__ == "__main__":
    image_path = "path/to/your/image.jpg"
    result_image = predict_image(image_path)
    cv2.imshow('Power Pole Detection', result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
8. 运行项目
确保你的数据集和训练好的权重已经放在相应的文件夹中。
在项目根目录下运行以下命令启动训练：
bash
深色版本
python src/train.py
训练完成后，运行以下命令进行评估：
bash
深色版本
python ultralytics/yolo/v8/detect/val.py --data power_pole_dataset.yaml --weights runs/detect/train/exp/weights/best.pt
运行以下命令进行推理：
bash
深色版本
python src/predict.py
9. 详细注释
train.py
导入库：导入subprocess库用于调用命令行命令。
定义路径：定义数据集配置文件、模型配置文件、预训练权重和输出目录。
训练模型：使用subprocess.run调用YOLOv8的训练命令。
predict.py
导入库：导入OpenCV、NumPy和YOLOv8。
加载模型：使用YOLO类加载训练好的权重。
定义类别名称：定义类别名称。
预测图像：定义一个函数predict_image，用于对单张图像进行电线杆检测，并在图像上绘制检测框和标签。
主函数：定义主函数，读取图像路径，调用predict_image函数进行检测，并显示结果。
