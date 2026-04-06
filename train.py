from ultralytics import YOLO
if __name__ == '__main__':
    # 1. 初始训练（冻结）
    model = YOLO("yolov8s.pt")
    model.train(data="data.yaml", epochs=50, freeze=10, name="stage1", device = 0)

    # # 2. 微调
    # model = YOLO("runs/detect/stage1/weights/best.pt")
    # model.train(data="data.yaml", epochs=50, freeze=0, name="stage2")

    # 3. 验证
    model.val(device = 0)

    # 4. 测试集评估
    model.val(split="test", device = 0)

    # 5. 推理
    model.predict("test.jpg", save=True, device = 0)