from ultralytics import YOLO
model=YOLO("yolo26n.pt")

model.train(
    data='Wrestling/data.yaml',
    epochs=100,
    patience=15,
    imgsz=640,
    batch=16,
    device=0,
    project='Wrestling/runs',
    name='wrestling_detector_v1'
)