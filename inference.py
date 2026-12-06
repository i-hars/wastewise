
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import transforms


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"

MODEL_PATH = CHECKPOINT_DIR / "mobilenetv3_large_torchscript.pt"
METADATA_PATH = CHECKPOINT_DIR / "model_metadata.json"


# --------------------------------------------------
# DEVICE
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# LOAD METADATA
# --------------------------------------------------

if not METADATA_PATH.is_file():
    raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

class_names = metadata["classes"]
preprocessing = metadata["preprocessing"]


# --------------------------------------------------
# RECONSTRUCT PREPROCESSING
# --------------------------------------------------

image_transform = transforms.Compose([
    transforms.Resize(preprocessing["resize"]),
    transforms.CenterCrop(preprocessing["center_crop"]),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=preprocessing["normalization"]["mean"],
        std=preprocessing["normalization"]["std"]
    )
])


# --------------------------------------------------
# LOAD TORCHSCRIPT MODEL
# --------------------------------------------------

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

wastewise_model = torch.jit.load(
    str(MODEL_PATH),
    map_location=DEVICE
)

wastewise_model.eval()


# --------------------------------------------------
# WASTE CLASSIFICATION FUNCTION
# --------------------------------------------------

def predict_waste(image_input):
    """
    Classify a waste image.

    Parameters:
        image_input: A PIL image or an image file path.

    Returns:
        A dictionary containing the prediction, confidence,
        top-three predictions, and original image dimensions.
    """

    try:
        # Accept an image path
        if isinstance(image_input, (str, Path)):
            image_path = Path(image_input)

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image file not found: {image_path}"
                )

            with Image.open(image_path) as img:
                image = img.convert("RGB")

        # Accept a PIL image
        elif isinstance(image_input, Image.Image):
            image = image_input.convert("RGB")

        else:
            raise TypeError(
                "Input must be a PIL image or image file path."
            )

        if image.width <= 0 or image.height <= 0:
            raise ValueError("Invalid image dimensions.")

        original_size = image.size

        # Apply preprocessing
        input_tensor = image_transform(image)
        input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

        # Run inference
        with torch.inference_mode():
            logits = wastewise_model(input_tensor)
            probabilities = F.softmax(logits, dim=1)

        # Get top predictions
        top_k = min(3, len(class_names))
        top_probs, top_indices = torch.topk(
            probabilities[0],
            k=top_k
        )

        top_predictions = []

        for probability, index in zip(
            top_probs.cpu().tolist(),
            top_indices.cpu().tolist()
        ):
            top_predictions.append({
                "class": class_names[index],
                "class_index": index,
                "confidence": probability
            })

        predicted_index = top_indices[0].item()
        confidence = top_probs[0].item()

        return {
            "success": True,
            "predicted_class": class_names[predicted_index],
            "class_index": predicted_index,
            "confidence": confidence,
            "confidence_percentage": round(confidence * 100, 2),
            "top_3_predictions": top_predictions,
            "image_size": original_size
        }

    except (
        FileNotFoundError,
        TypeError,
        ValueError,
        UnidentifiedImageError,
        OSError
    ) as error:
        return {
            "success": False,
            "error": str(error)
        }
