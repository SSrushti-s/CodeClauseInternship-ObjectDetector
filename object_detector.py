import torch
import torchvision
import cv2
import numpy as np
MODEL = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
IMAGE_PATH = "road_with_obj.webp" # change this with the image path  name
CONFIDENCE_THRESHOLD = 0.5  # Only show detections with confidence > 50%
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def run_pytorch_detector(image_path):
    """
    Loads an image, runs it through the PyTorch object detection model,and displays the results.
    """
    print("Loading the PyTorch model...")
    MODEL.eval()
    try:
        image = cv2.imread(image_path)
        if image is None:# when there is no image at the path
            print(f"Error: Could not read the image at {image_path}")
            return
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = torchvision.transforms.ToTensor()(image_rgb)
        image_tensor = image_tensor.unsqueeze(0)
    except Exception as e:
        print(f"Error: {e}")
        return
    # Now , we run the model
    print("Running detection...")
    with torch.no_grad(): 
        predictions = MODEL(image_tensor)
    print("Detection complete!")

    # Here we use numpy 
    pred_boxes = predictions[0]['boxes'].detach().numpy()
    pred_scores = predictions[0]['scores'].detach().numpy()
    pred_labels = predictions[0]['labels'].detach().numpy()

    for i in range(len(pred_scores)):
        if pred_scores[i] > CONFIDENCE_THRESHOLD:
            box = pred_boxes[i].astype(int)
            left, top, right, bottom = box[0], box[1], box[2], box[3]

            label_index = pred_labels[i]
            class_name = COCO_INSTANCE_CATEGORY_NAMES[label_index]
            
            cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
            
            label = f"{class_name}: {int(pred_scores[i] * 100)}%"
            cv2.putText(image, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    display_width = 1200
    
    height, width, _ = image.shape
    aspect_ratio = height / width
    display_height = int(display_width * aspect_ratio)
    
    resized_image = cv2.resize(image, (display_width, display_height))
    cv2.imshow('PyTorch Object Detection Result', resized_image)
    print("Detection complete.Now, Press any key to close the window.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    run_pytorch_detector(IMAGE_PATH)
