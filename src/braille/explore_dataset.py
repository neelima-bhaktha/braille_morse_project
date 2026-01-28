import os
from PIL import Image
import matplotlib.pyplot as plt

# Path to the dataset (one class for inspection)
DATA_DIR = os.path.join("data", "braille_clean", "a")

# Check if path exists
if not os.path.exists(DATA_DIR):
    raise FileNotFoundError(f"Path not found: {DATA_DIR}")

# Get a few image filenames
image_files = sorted(os.listdir(DATA_DIR))[:6]

# Create a figure
plt.figure(figsize=(10, 4))

for i, img_name in enumerate(image_files):
    img_path = os.path.join(DATA_DIR, img_name)

    # Open image
    img = Image.open(img_path)

    # Plot
    plt.subplot(1, 6, i + 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title("a")

plt.suptitle("Sample Braille images for letter 'a'")
plt.tight_layout()
plt.show()
