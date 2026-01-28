import cv2
from src.braille.segment import segment_braille_cells

image_path = "data/sample_image.png"

cells = segment_braille_cells(image_path)

print("Number of detected cells:", len(cells))

for i, cell in enumerate(cells):
    cv2.imshow(f"Cell {i}", cell)

cv2.waitKey(0)
cv2.destroyAllWindows()
