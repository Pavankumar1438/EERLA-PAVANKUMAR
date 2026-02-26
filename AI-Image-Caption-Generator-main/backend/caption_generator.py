from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

# Load model & processor once to avoid reloading on every request
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("cpu")

def generate_caption(image):
    inputs = processor(images=image, return_tensors="pt")

    output = model.generate(
        pixel_values=inputs["pixel_values"],
        max_length=50
    )

    caption = processor.batch_decode(output, skip_special_tokens=True)[0]
    return caption
