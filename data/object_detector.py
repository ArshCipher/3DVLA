# data/object_detector.py
import torch
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

class ObjectDetector:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        # Use smaller model for CALVIN compatibility
        self.processor = AutoImageProcessor.from_pretrained("facebook/detr-resnet-18")
        self.model = AutoModelForObjectDetection.from_pretrained("facebook/detr-resnet-18")
        
        # Optimization for CALVIN's 128x128 images
        self.model = self.model.to(self.device).half()  # Half-precision
        self.model.eval()
        
    @torch.no_grad()
    def detect_objects(self, image, threshold=0.7):
        """Lightweight object detection for CALVIN dataset"""
        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
            
        # Resize to expected input size
        image = image.resize((224, 224))  # Standard size for DETR
        
        # Process with half-precision
        inputs = self.processor(images=image, return_tensors="pt").to(self.device).half()
        
        # Inference
        outputs = self.model(**inputs)
        
        # Post-process with CALVIN-specific optimizations
        target_sizes = torch.tensor([image.size[::-1]]).to(self.device)
        results = self.processor.post_process_object_detection(
            outputs, 
            target_sizes=target_sizes, 
            threshold=threshold
        )[0]

        # Convert to relative coordinates [x_center, y_center, width, height]
        detections = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            # Convert to relative coordinates
            img_width, img_height = image.size
            box = [
                box[0].item()/img_width,   # x_min
                box[1].item()/img_height,  # y_min
                box[2].item()/img_width,   # x_max
                box[3].item()/img_height   # y_max
            ]
            
            detections.append({
                "label": self.model.config.id2label[label.item()],
                "score": score.item(),
                "box": [round(coord, 3) for coord in box]
            })

        # Filter for common CALVIN objects (adjust based on your dataset)
        calvin_labels = {"bottle", "cup", "bowl", "book", "chair"}
        detections = [d for d in detections if d["label"].lower() in calvin_labels]

        return detections
