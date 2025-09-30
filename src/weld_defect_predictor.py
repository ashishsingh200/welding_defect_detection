import os
import logging
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
import torch
from pathlib import Path
import yaml

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('weld_defect_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def validate_paths(data_yaml):
    """Validate dataset paths in data.yaml."""
    try:
        base_dir = os.path.dirname(data_yaml)
        with open(data_yaml, 'r') as f:
            config = yaml.safe_load(f)
        
        for split in ['train', 'val', 'test']:
            rel_path = config.get(split, '')
            if rel_path:
                abs_path = os.path.join(base_dir, rel_path)
                if not os.path.exists(abs_path):
                    logger.error(f"{split.capitalize()} path {abs_path} does not exist.")
                    return False
        return True
    except Exception as e:
        logger.error(f"Path validation failed: {str(e)}")
        return False

def create_learning_curve_plot(results_csv, output_dir):
    """Create learning curve plot as JPG for training metrics."""
    try:
        logger.info(f"Reading training metrics from {results_csv}")
        df = pd.read_csv(results_csv)
        
        # Extract relevant columns
        epochs = df['epoch']
        metrics = {
            'Train Box Loss': df['train/box_loss'],
            'Train Class Loss': df['train/cls_loss'],
            'Train DFL Loss': df['train/dfl_loss'],
            'Val mAP@0.5': df['metrics/mAP50(B)']
        }
        
        # Plot learning curves
        plt.figure(figsize=(10, 6))
        for label, data in metrics.items():
            plt.plot(epochs, data, label=label)
        
        plt.xlabel('Epoch')
        plt.ylabel('Metric Value')
        plt.title('Learning Curves: Training Metrics Over Epochs')
        plt.legend()
        plt.grid(True)
        
        # Save as JPG
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'learning_curve.jpg')
        plt.savefig(output_path, format='jpg', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Learning curve plot saved to {output_path}")
        
        return output_path
    except Exception as e:
        logger.error(f"Failed to create learning curve plot: {str(e)}")
        return None

def create_accuracy_plot(results_csv, output_dir):
    """Create accuracy plot as JPG for validation metrics."""
    try:
        logger.info(f"Reading validation metrics from {results_csv}")
        df = pd.read_csv(results_csv)
        
        # Plot accuracy curves
        plt.figure(figsize=(10, 6))
        plt.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5')
        plt.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95')
        
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy Score')
        plt.title('Accuracy Scores Over Epochs')
        plt.legend()
        plt.grid(True)
        
        # Save as JPG
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'accuracy_plot.jpg')
        plt.savefig(output_path, format='jpg', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Accuracy plot saved to {output_path}")
        
        return output_path
    except Exception as e:
        logger.error(f"Failed to create accuracy plot: {str(e)}")
        return None

def train_yolo_model(data_yaml, model_save_path, epochs=50, img_size=640, graph_dir=None):
    """Train YOLOv8 model and save to specified path."""
    try:
        if not validate_paths(data_yaml):
            raise ValueError("Invalid dataset paths in data.yaml")
        
        logger.info("Starting YOLOv8 model training...")
        model = YOLO('yolov8n.pt')  # Load pre-trained YOLOv8 nano model
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {device}")
        
        # Train the model
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=img_size,
            device=device,
            batch=16,
            workers=4,
            name='weld_defect_model',
            project='runs/train',
            augment=True,
            patience=10,
            save_period=5
        )
        
        # **MODIFICATION START**
        # Access and print the final accuracy score to the log file
        try:
            final_map50 = results.results_dict.get('metrics/mAP50(B)')
            if final_map50 is not None:
                logger.info(f"Training completed. Final mAP@0.5 accuracy: {final_map50:.4f}")
            else:
                logger.warning("Final mAP@0.5 score not found in training results.")
        except AttributeError:
            logger.error("Could not retrieve results dictionary. Check YOLO version and training output.")
        # **MODIFICATION END**

        # Save the best model
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        best_model_path = Path('runs/train/weld_defect_model/weights/best.pt')
        if best_model_path.exists():
            model.save(model_save_path)
            logger.info(f"Model saved to {model_save_path}")
        
        # Generate learning curve and accuracy plots
        results_csv = 'runs/train/weld_defect_model/results.csv'
        if os.path.exists(results_csv) and graph_dir:
            create_learning_curve_plot(results_csv, graph_dir)
            create_accuracy_plot(results_csv, graph_dir)
        
        return model
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

def predict_weld_quality(image_path, model_path):
    """Predict weld quality using saved model."""
    try:
        if not os.path.exists(image_path):
            logger.error(f"Image {image_path} not found.")
            return f"Error: Image {image_path} not found."
        
        if not os.path.exists(model_path):
            logger.error(f"Model {model_path} not found.")
            return f"Error: Model {model_path} not found."
        
        logger.info(f"Loading model from {model_path} for inference...")
        model = YOLO(model_path)
        
        # Run inference
        results = model(image_path, verbose=False)
        logger.info(f"Processed image: {image_path}")
        
        # Analyze detections
        detections = results[0].boxes
        class_ids = detections.cls.cpu().numpy() if detections.cls is not None else []
        
        # Determine weld quality
        if len(class_ids) == 0:
            logger.info("No welds detected in the image.")
            return "No Welds Detected"
        
        has_bad_weld = any(cls in [0, 2] for cls in class_ids)
        has_good_weld = 1 in class_ids
        
        if has_bad_weld:
            logger.info("Bad Weld or Defect detected.")
            return "Bad Weld"
        elif has_good_weld:
            logger.info("Only Good Weld detected.")
            return "Good Weld"
        else:
            logger.info("Unexpected detection case.")
            return "Unknown"
    except Exception as e:
        logger.error(f"Inference failed: {str(e)}")
        return f"Error: {str(e)}"

def main():
    # Dataset and output configuration
    data_yaml = '/Users/ashishsingh/Desktop/Welding Defect-Object Detection/data/data.yaml'
    model_save_path = '/Users/ashishsingh/Desktop/Welding Defect-Object Detection/models/best.pt'
    graph_dir = '/Users/ashishsingh/Desktop/Welding Defect-Object Detection/graph'
    
    # Verify data.yaml exists
    if not os.path.exists(data_yaml):
        logger.error(f"Data YAML file not found at {data_yaml}")
        return
    
    # Train and save the model
    logger.info("Initiating model training...")
    try:
        train_yolo_model(data_yaml, model_save_path, epochs=2, img_size=640, graph_dir=graph_dir)
    except Exception as e:
        logger.error(f"Training process aborted: {e}")
        return
    
    # Example inference using saved model
    test_image = '/Users/ashishsingh/Desktop/Welding Defect-Object Detection/data/test/images/image_001.jpg'
    if os.path.exists(test_image):
        result = predict_weld_quality(test_image, model_save_path)
        logger.info(f"Prediction for {test_image}: {result}")
    else:
        logger.warning(f"Test image {test_image} not found. Provide a valid image path for inference.")
        logger.info(f"To predict on a custom image, use: predict_weld_quality('/path/to/your_image.jpg', '{model_save_path}')")

if __name__ == "__main__":
    main()