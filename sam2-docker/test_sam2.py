#!/usr/bin/env python3
"""Test script for SAM2 API"""

import base64
import requests
from pathlib import Path

# Configuration
SAM2_URL = "http://localhost:8000"
TEST_IMAGE = "shared_data/test_image.jpg"

def test_health():
    """Test health endpoint"""
    print("Testing health endpoint...")
    response = requests.get(f"{SAM2_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_segment_with_point():
    """Test segmentation with point prompt"""
    print("\nTesting segmentation with point prompt...")
    
    # Read and encode image
    image_path = Path(TEST_IMAGE)
    if not image_path.exists():
        print(f"Error: Test image not found at {image_path}")
        return False
    
    with open(image_path, "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode("utf-8")
    
    # Create request - point at center of image (approximate cat location)
    request_data = {
        "image_base64": image_base64,
        "points": [{"x": 600, "y": 400, "label": 1}],  # Foreground point
        "model_size": "tiny",
        "multimask_output": False
    }
    
    print(f"Sending request to {SAM2_URL}/segment...")
    response = requests.post(f"{SAM2_URL}/segment", json=request_data)
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"Number of masks: {len(result['masks_base64'])}")
        print(f"Scores: {result['scores']}")
        print(f"Mask shape: {result['mask_shape']}")
        
        # Save the mask
        if result['masks_base64']:
            mask_bytes = base64.b64decode(result['masks_base64'][0])
            mask_path = "shared_data/output_mask.png"
            with open(mask_path, "wb") as f:
                f.write(mask_bytes)
            print(f"Mask saved to {mask_path}")
        
        return True
    else:
        print(f"Error: {response.text}")
        return False

def test_segment_file():
    """Test segmentation with file upload"""
    print("\nTesting segmentation with file upload...")
    
    image_path = Path(TEST_IMAGE)
    if not image_path.exists():
        print(f"Error: Test image not found at {image_path}")
        return False
    
    with open(image_path, "rb") as f:
        files = {"file": f}
        data = {
            "points": '[{"x": 600, "y": 400, "label": 1}]',
            "model_size": "tiny"
        }
        
        print(f"Uploading image to {SAM2_URL}/segment/file...")
        response = requests.post(f"{SAM2_URL}/segment/file", files=files, data=data)
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"Number of masks: {len(result['masks_base64'])}")
        print(f"Scores: {result['scores']}")
        return True
    else:
        print(f"Error: {response.text}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("SAM2 API Test")
    print("=" * 50)
    
    # Run tests
    all_passed = True
    
    if not test_health():
        print("Health check failed!")
        all_passed = False
    
    if not test_segment_with_point():
        print("Point segmentation failed!")
        all_passed = False
    
    if not test_segment_file():
        print("File upload segmentation failed!")
        all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("All tests PASSED!")
    else:
        print("Some tests FAILED!")
    print("=" * 50)
