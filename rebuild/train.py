from ultralytics import YOLO
from roboflow import Roboflow

if __name__ == '__main__':
    rf = Roboflow(api_key="96FRht2pIaujDt7JWF0G")
    project = rf.workspace("cmu-5h9uo").project("testnew-35p6c")
    version = project.version(4)
    dataset = version.download("yolov8")
    model = YOLO("yolov8m-seg.pt")
    results = model.train(data="Testnew-4/data.yaml", imgsz=640, batch=10, epochs=100, plots=True)


