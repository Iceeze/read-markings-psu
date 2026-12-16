import cv2

from src.config import MODELS, OPENCV_THREADS
from src.finetune import finetune
from src.prepare_dataset import prepare_dataset
from src.train_digits import train_digits

if __name__ == "__main__":
    cv2.setNumThreads(OPENCV_THREADS)
    MODELS.mkdir(exist_ok=True)
    rows = prepare_dataset()
    templates, approved = finetune(rows)
    train_digits(rows, templates, approved)
    print("Готовые модели сохранены в", MODELS)
