"""
Example client for the SAM2 + SAM3 API.
Use this in your Franka robot perception pipeline to call the server.

This client can be used from:
1. Another Docker container on the same network
2. The host machine
3. Any machine that can reach the SAM2 server
"""

import base64
import requests
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

# ============================================================================
# Configuration
# ============================================================================

# When calling from another Docker container on the same network:
SAM2_URL_DOCKER = "http://sam2-server:8000"

# When calling from host machine:
SAM2_URL_HOST = "http://localhost:8000"


class SAM2Client:
    """
    Client for SAM2 REST API.
    Use this class in your Franka perception pipeline.
    """
    
    def __init__(self, base_url: str = SAM2_URL_DOCKER):
        """
        Initialize SAM2 client.
        
        Args:
            base_url: URL of SAM2 server. 
                     Use "http://sam2-server:8000" from Docker containers.
                     Use "http://localhost:8000" from host.
        """
        self.base_url = base_url.rstrip("/")
    
    def health_check(self) -> dict:
        """Check if SAM2 server is healthy."""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def segment_image(
        self,
        image: np.ndarray,
        points: Optional[List[Tuple[int, int, int]]] = None,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        model_size: str = "large",
        multimask_output: bool = False,
        text_prompt: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Segment an image using SAM2 or SAM3.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            points: List of (x, y, label) tuples. label=1 for foreground, 0 for background
            boxes: List of (x1, y1, x2, y2) bounding boxes
            model_size: "tiny", "small", "base_plus", "large", or "sam3"
            multimask_output: If True, returns multiple mask candidates
            text_prompt: Optional SAM3 text prompt
            confidence_threshold: Optional SAM3 grounding threshold
        
        Returns:
            masks: List of binary masks as numpy arrays
            scores: List of confidence scores
        """
        # Import PIL here to avoid dependency issues
        from PIL import Image
        import io
        
        # Convert numpy array to base64
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        pil_image = Image.fromarray(image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        
        # Build request
        request_data = {
            "image_base64": image_base64,
            "model_size": model_size,
            "multimask_output": multimask_output
        }

        if text_prompt:
            request_data["text_prompt"] = text_prompt

        if confidence_threshold is not None:
            request_data["confidence_threshold"] = float(confidence_threshold)
        
        if points:
            request_data["points"] = [
                {"x": p[0], "y": p[1], "label": p[2]} for p in points
            ]
        
        if boxes:
            request_data["boxes"] = [
                {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]} for b in boxes
            ]
        
        # Send request
        response = requests.post(
            f"{self.base_url}/segment",
            json=request_data
        )
        response.raise_for_status()
        result = response.json()
        
        # Decode masks
        masks = []
        for mask_b64 in result["masks_base64"]:
            mask_bytes = base64.b64decode(mask_b64)
            mask_image = Image.open(io.BytesIO(mask_bytes))
            mask_array = np.array(mask_image) > 127  # Convert to boolean
            masks.append(mask_array)
        
        return masks, result["scores"]
    
    def segment_file(
        self,
        image_path: str,
        points: Optional[List[Tuple[int, int, int]]] = None,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        model_size: str = "large",
        text_prompt: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Segment an image file using SAM2.
        
        Args:
            image_path: Path to image file
            points: List of (x, y, label) tuples
            boxes: List of (x1, y1, x2, y2) bounding boxes
            model_size: Model size to use
            text_prompt: Optional SAM3 text prompt
            confidence_threshold: Optional SAM3 grounding threshold
        
        Returns:
            masks: List of binary masks
            scores: List of confidence scores
        """
        import json
        from PIL import Image
        import io
        
        # Prepare multipart form data
        files = {"file": open(image_path, "rb")}
        data = {"model_size": model_size}

        if text_prompt:
            data["text_prompt"] = text_prompt

        if confidence_threshold is not None:
            data["confidence_threshold"] = str(float(confidence_threshold))
        
        if points:
            data["points"] = json.dumps([
                {"x": p[0], "y": p[1], "label": p[2]} for p in points
            ])
        
        if boxes:
            data["boxes"] = json.dumps([
                {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]} for b in boxes
            ])
        
        response = requests.post(
            f"{self.base_url}/segment/file",
            files=files,
            data=data
        )
        response.raise_for_status()
        result = response.json()
        
        # Decode masks
        masks = []
        for mask_b64 in result["masks_base64"]:
            mask_bytes = base64.b64decode(mask_b64)
            mask_image = Image.open(io.BytesIO(mask_bytes))
            mask_array = np.array(mask_image) > 127
            masks.append(mask_array)
        
        return masks, result["scores"]


# ============================================================================
# Example Usage
# ============================================================================

def example_usage():
    """
    Example showing how to use SAM2 client in Franka perception pipeline.
    """
    import cv2
    
    # Initialize client
    # Use SAM2_URL_DOCKER when running from Franka container
    # Use SAM2_URL_HOST when running from host machine
    client = SAM2Client(base_url=SAM2_URL_HOST)
    
    # Check health
    print("Checking SAM2 server health...")
    health = client.health_check()
    print(f"Server status: {health['status']}")
    print(f"GPU available: {health['gpu_available']}")
    print(f"Models loaded: {health['models_loaded']}")
    
    # Load test image
    # Replace with your camera image from Franka
    image_path = "test_image.jpg"
    if not Path(image_path).exists():
        print(f"Please provide a test image at {image_path}")
        return
    
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Example 1: Segment with point prompt
    # Point at the object you want to segment
    print("\nSegmenting with point prompt...")
    point_x, point_y = 500, 400  # Adjust based on your image
    masks, scores = client.segment_image(
        image=image_rgb,
        points=[(point_x, point_y, 1)],  # 1 = foreground
        model_size="large"
    )
    print(f"Generated {len(masks)} masks")
    print(f"Scores: {scores}")
    
    # Example 2: Segment with bounding box
    print("\nSegmenting with bounding box...")
    masks, scores = client.segment_image(
        image=image_rgb,
        boxes=[(100, 100, 400, 400)],  # x1, y1, x2, y2
        model_size="large"
    )
    print(f"Generated {len(masks)} masks")
    
    # Example 3: Combine point and box
    print("\nSegmenting with point + box...")
    masks, scores = client.segment_image(
        image=image_rgb,
        points=[(250, 250, 1)],  # Foreground point
        boxes=[(100, 100, 400, 400)],
        model_size="large"
    )
    print(f"Generated {len(masks)} masks")
    
    # Save result (optional)
    if masks:
        best_mask = masks[0]
        # Create visualization
        overlay = image_rgb.copy()
        overlay[best_mask] = [0, 255, 0]  # Green overlay
        result = cv2.addWeighted(image_rgb, 0.7, overlay, 0.3, 0)
        cv2.imwrite("segmentation_result.jpg", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        print("Saved result to segmentation_result.jpg")


# ============================================================================
# ROS Integration Example (for Franka)
# ============================================================================

def ros_integration_example():
    """
    Example showing ROS integration for Franka perception pipeline.
    
    Prerequisites:
    - ROS installed in Franka container
    - cv_bridge package
    - sensor_msgs
    """
    print("""
    # In your Franka ROS node, you can integrate SAM2 like this:
    
    import rospy
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge
    
    class FrankaPerceptionNode:
        def __init__(self):
            self.bridge = CvBridge()
            self.sam2_client = SAM2Client(base_url="http://sam2-server:8000")
            
            # Subscribe to camera topic
            rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback)
        
        def image_callback(self, msg):
            # Convert ROS image to numpy
            cv_image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
            
            # Get object detection results (e.g., from YOLO or other detector)
            # For this example, assume we have a bounding box
            bbox = self.get_detection_bbox(cv_image)
            
            if bbox:
                # Use SAM2 for precise segmentation
                masks, scores = self.sam2_client.segment_image(
                    image=cv_image,
                    boxes=[bbox],
                    model_size="large"
                )
                
                if masks:
                    # Use mask for grasp planning, etc.
                    self.process_segmentation(masks[0], scores[0])
        
        def get_detection_bbox(self, image):
            # Your object detection logic here
            # Returns (x1, y1, x2, y2) or None
            pass
        
        def process_segmentation(self, mask, score):
            # Use segmentation mask for:
            # - Point cloud filtering
            # - Grasp point selection
            # - Collision avoidance
            pass
    """)


if __name__ == "__main__":
    example_usage()
