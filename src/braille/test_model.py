import torch
from src.braille.model import BrailleCNN

model = BrailleCNN()

dummy_input = torch.randn(1, 1, 64, 64)
output = model(dummy_input)

print("Output shape:", output.shape)
