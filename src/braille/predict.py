import torch
from PIL import Image

from src.braille.model import BrailleCNN
from src.braille.preprocess import get_eval_transforms


def predict_image(image_path, model_path="models/braille_cnn.pth"):
    """
    Predicts the Braille character from a single image.

    Args:
        image_path (str): Path to the image file
        model_path (str): Path to saved model weights

    Returns:
        predicted_char (str)
        confidence (float)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = BrailleCNN()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Preprocessing
    transform = get_eval_transforms()

    # Load and preprocess image
    image = Image.open(image_path).convert("L")
    image = transform(image)
    image = image.unsqueeze(0).to(device)  # add batch dimension

    # Prediction
    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_index = torch.max(probabilities, dim=1)

    # Convert index to character
    predicted_char = chr(predicted_index.item() + ord("a"))

    return predicted_char, confidence.item()


if __name__ == "__main__":
    # Example usage (replace with an actual image path)
    test_image_path = "data/braille_clean/a/a1.JPG0dim.jpg"

    char, conf = predict_image(test_image_path)
    print(f"Predicted character: {char}")
    print(f"Confidence: {conf:.2f}")
