# text_classifier.py
import os
import yaml
import logging

# Fix protobuf and PaddlePaddle compatibility issues
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['FLAGS_use_cuda'] = 'False'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['FLAGS_allocator_strategy'] = 'auto_growth'

import paddle
import cv2
import numpy as np
from ppcls.arch import build_model
from ppcls.data import create_operators

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize PaddleClas logger to prevent NoneType errors
try:
    from ppcls.utils import logger as ppcls_logger
    ppcls_logger.init_logger()
except Exception:
    pass  # If logger init fails, continue anyway

class TextClassifier:
    def __init__(self, config_path, model_weights_path):
        logger.info("Initializing Text Classifier...")
        try:
            logger.info("Loading config file...")
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info("Config loaded successfully")

            logger.info("Building model...")
            self.model = build_model(config)
            logger.info("Model built successfully")
            
            logger.info("Loading model weights...")
            model_dict = paddle.load(model_weights_path)
            self.model.set_state_dict(model_dict)
            self.model.eval()
            logger.info("Model weights loaded successfully")

            logger.info("Creating preprocessing operators...")
            self.preprocess_ops = create_operators(config['Infer']['transforms'])
            logger.info("Preprocessing operators created successfully")
            
            logger.info("Loading class labels...")
            # Fix the class_id_map_file path - make it relative to config file location
            config_dir = os.path.dirname(config_path)
            class_id_map_file = config['Infer']['PostProcess']['class_id_map_file']
            
            # If the path doesn't exist, try to find it in the same directory as config
            if not os.path.exists(class_id_map_file):
                local_class_map = os.path.join(config_dir, "class_id_map.txt")
                if os.path.exists(local_class_map):
                    class_id_map_file = local_class_map
                    logger.info(f"Using local class_id_map file: {class_id_map_file}")
            
            self.class_labels = self._load_class_labels(class_id_map_file)
            logger.info("Class labels loaded successfully")
            logger.info("Text Classifier initialized successfully.")
            
        except Exception as e:
            logger.error(f"Error during initialization: {e}")
            import traceback
            traceback.print_exc()
            raise e

    def _load_class_labels(self, file_path):
        labels_map = {}
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        class_id = int(parts[0])
                        class_name = " ".join(parts[1:])
                        labels_map[class_id] = class_name
        except Exception as e:
            logger.warning(f"Could not load class labels from {file_path}. Error: {e}")
        return labels_map

    def _preprocess(self, image_np):
        # The create_operators pipeline expects the raw image
        data = image_np
        for op in self.preprocess_ops:
            data = op(data)
        return data

    def predict(self, image_np):
        """
        Predicts the class for a given image.
        Args:
            image_np (np.ndarray): Image in BGR format from cv2.
        Returns:
            str: The predicted class label.
        """
        # Ensure image is in RGB format for consistency with training
        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)

        preprocessed_image = self._preprocess(image_rgb)
        
        input_tensor = paddle.to_tensor(preprocessed_image).unsqueeze(0)

        with paddle.no_grad():
            output = self.model(input_tensor)
        
        predicted_class_id = paddle.argmax(output, axis=1).numpy()[0]
        
        # Log prediction details for debugging
        probabilities = paddle.nn.functional.softmax(output, axis=1).numpy()[0]
        logger.debug(f"Prediction - Raw output: {output.numpy()[0]}")
        logger.debug(f"Prediction - Probabilities: {probabilities}")
        logger.debug(f"Prediction - Class 0 (handwritten): {probabilities[0]:.3f}")
        logger.debug(f"Prediction - Class 1 (printed): {probabilities[1]:.3f}")
        logger.debug(f"Prediction - Predicted class ID: {predicted_class_id}")
        
        return self.class_labels.get(predicted_class_id, "unknown")