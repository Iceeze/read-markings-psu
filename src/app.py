from functools import cache
from pathlib import Path

from flask import Flask, render_template, request
from PIL import Image

from src.config import HOST, PORT
from src.marking import load_pixels
from src.reader import Reader

app = Flask(__name__)


@cache
def get_reader():
    return Reader()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/recognize")
def recognize():
    photo = request.files.get("photo")
    if not photo:
        return {"error": "Выберите фотографию."}, 400

    if Path(photo.filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        return {"error": "Выберите файл JPG или PNG."}, 400

    try:
        pixels = load_pixels(photo.stream, formats=["JPEG", "PNG"])
    except (OSError, ValueError, Image.DecompressionBombError):
        return {
            "error": "Не удалось открыть фото. Проверьте файл или выберите другое изображение."
        }, 400

    return {"number": get_reader()(pixels)}


if __name__ == "__main__":
    get_reader()
    app.run(host=HOST, port=PORT, threaded=False)
