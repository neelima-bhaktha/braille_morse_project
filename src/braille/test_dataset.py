from src.braille.dataset import BrailleImageDataset
from src.braille.preprocess import get_train_transforms

# Create transforms
transforms = get_train_transforms(image_size=64)

# Create dataset
dataset = BrailleImageDataset(
    data_dir="data/braille_clean",
    transform=transforms
)

print("Total samples:", len(dataset))

image, label = dataset[0]

print("Label:", label)
print("Image shape:", image.shape)
print("Min pixel value:", image.min().item())
print("Max pixel value:", image.max().item())
