import cv2
from PIL import Image
import numpy as np

from src.braille.segment import segment_braille_cells
from src.braille.predict import predict_image


def braille_script_to_text(image_path):
    """
    Converts a Braille script image into English text.
    """

    cell_images = segment_braille_cells(image_path)

    predicted_chars = []

    for cell in cell_images:
        # Convert OpenCV image → PIL
        pil_img = Image.fromarray(cell)

        # Save temporarily (predict_image expects a path)
        temp_path = "temp_cell.png"
        pil_img.save(temp_path)

        char, _ = predict_image(temp_path)
        predicted_chars.append(char)

    return "".join(predicted_chars)


if __name__ == "__main__":
    image_path = "data/sample_image.png"

    text = braille_script_to_text(image_path)
    print("Predicted text:", text)
