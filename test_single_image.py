import os
import torch
import torchvision.transforms as transforms
from PIL import Image
from models.clip_models import CLIPModelShuffleAttentionPenultimateLayer

# Configuration Constants
MEAN = [0.48145466, 0.4578275, 0.40821073]  # CLIP Mean
STD = [0.26862954, 0.26130258, 0.27577711]  # CLIP Std
CHECKPOINT_PATH = 'ckpt/classifier.pth'     # Default path as per README

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_d3_model(checkpoint_path=CHECKPOINT_PATH):
    """
    Initializes the D3 model and loads the pretrained attention head weights.
    """
    device = get_device()
    print(f"Loading model on {device}...")
    
    # Initialize the model structure used in D3
    # Parameters matching validate_for_robustness.py: 
    # ViT-L/14, shuffle_times=1, original_times=1, patch_size=14
    model = CLIPModelShuffleAttentionPenultimateLayer(
        "ViT-L/14", 
        shuffle_times=1, 
        original_times=1, 
        patch_size=[14]
    )
    
    # Load the trained weights for the attention head
    if os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    else:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Please check the path.")

    model.to(device)
    model.eval()
    return model

def preprocess_image(image_path):
    """
    Reads and preprocesses an image for the D3 model (Resize -> Tensor -> Normalize).
    """
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error opening image: {e}")
        return None

    # Transform pipeline matching the validation script
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    
    return transform(img).unsqueeze(0) # Add batch dimension [1, C, H, W]

def predict(model, image_tensor):
    """
    Performs inference and returns the probability of the image being Fake.
    """
    device = get_device()
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        # Forward pass
        output = model(image_tensor)
        
        # Handle output shape (B, 1)
        if output.shape[-1] == 2:
            output = output[:, 0]
        
        # Apply sigmoid to get probability (0 to 1)
        # Class 0 = Real, Class 1 = Fake
        prob = output.sigmoid().item()
        
    return prob

def main():
    # 1. Load the Model
    try:
        model = load_d3_model()
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    while True:
        # 2. Get Input Image
        print("\n" + "="*40)
        image_path = input("Enter the path to an image (or 'q' to quit): ").strip()
        
        if image_path.lower() == 'q':
            break
            
        # Remove quotes if user dragged and dropped file
        image_path = image_path.strip('"').strip("'")
        
        if not os.path.exists(image_path):
            print("File does not exist. Try again.")
            continue

        # 3. Preprocess
        img_tensor = preprocess_image(image_path)
        if img_tensor is None:
            continue

        # 4. Predict
        fake_probability = predict(model, img_tensor)
        
        # 5. Interpret Result
        threshold = 0.5
        label = "FAKE" if fake_probability > threshold else "REAL"
        confidence = fake_probability if label == "FAKE" else 1 - fake_probability
        
        print("-" * 20)
        print(f"Result: {label}")
        print(f"Fake Probability: {fake_probability:.4f}")
        print("-" * 20)

if __name__ == "__main__":
    main()