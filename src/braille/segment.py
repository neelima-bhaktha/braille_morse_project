import cv2
import numpy as np


def segment_braille_cells(image_path, x_threshold=40):
    """
    Segments a Braille script image into individual Braille cell images.

    Groups individual Braille dots into cells based on horizontal proximity.
    """

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at path: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Extract dot bounding boxes
    dots = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h > 50:
            dots.append((x, y, w, h))

    # Sort dots left to right
    dots = sorted(dots, key=lambda d: d[0])

    # Group dots into cells
    cells = []
    current_cell = []

    for dot in dots:
        if not current_cell:
            current_cell.append(dot)
            continue

        prev_x = current_cell[-1][0]
        curr_x = dot[0]

        if abs(curr_x - prev_x) < x_threshold:
            current_cell.append(dot)
        else:
            cells.append(current_cell)
            current_cell = [dot]

    if current_cell:
        cells.append(current_cell)

    # Merge dots in each cell into one bounding box
    cell_images = []
    for cell in cells:
        xs = [d[0] for d in cell]
        ys = [d[1] for d in cell]
        ws = [d[2] for d in cell]
        hs = [d[3] for d in cell]

        x_min = min(xs)
        y_min = min(ys)
        x_max = max(x + w for x, _, w, _ in cell)
        y_max = max(y + h for _, y, _, h in cell)

        cell_img = gray[y_min:y_max, x_min:x_max]
        cell_images.append(cell_img)

    return cell_images
