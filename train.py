from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.train(
    data="data/cavity_dataset/dataset.yaml",
    epochs=50,
    imgsz=640,
)