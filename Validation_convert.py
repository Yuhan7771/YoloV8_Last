import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

def visualize_yolo_labels(img_path, label_path, output_path=None):
    """
    Visualize YOLO segmentation labels overlaid on the original image
    """
    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not load image: {img_path}")
        return
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    
    # Create overlay
    overlay = img_rgb.copy()
    
    # Read labels
    if not os.path.exists(label_path):
        print(f"No labels found: {label_path}")
        return
    
    with open(label_path, 'r') as f:
        labels = f.readlines()
    
    if not labels:
        print(f"Empty label file: {label_path}")
        return
    
    # Colors for different classes
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    
    for i, label in enumerate(labels):
        parts = label.strip().split()
        if len(parts) < 7:  # class_id + at least 3 points
            continue
            
        class_id = int(parts[0])
        coords = [float(x) for x in parts[1:]]
        
        # Convert normalized coordinates to pixel coordinates
        points = []
        for j in range(0, len(coords), 2):
            x = int(coords[j] * w)
            y = int(coords[j + 1] * h)
            points.append([x, y])
        
        # Draw polygon
        points = np.array(points, dtype=np.int32)
        color = colors[class_id % len(colors)]
        
        # Fill polygon with transparency
        cv2.fillPoly(overlay, [points], color)
        
        # Draw polygon outline
        cv2.polylines(img_rgb, [points], True, color, 2)
    
    # Blend overlay with original image
    alpha = 0.3
    result = cv2.addWeighted(img_rgb, 1 - alpha, overlay, alpha, 0)
    
    # Display
    plt.figure(figsize=(12, 8))
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(result)
    plt.title('With YOLO Labels')
    plt.axis('off')
    
    if output_path:
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        print(f"Visualization saved: {output_path}")
    else:
        plt.show()

def analyze_dataset_statistics(label_dir):
    """
    Analyze the converted dataset statistics
    """
    print("📊 Dataset Analysis")
    print("=" * 40)
    
    total_files = 0
    total_objects = 0
    files_with_objects = 0
    points_per_object = []
    
    for fname in os.listdir(label_dir):
        if not fname.endswith('.txt'):
            continue
            
        total_files += 1
        filepath = os.path.join(label_dir, fname)
        
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        if lines:
            files_with_objects += 1
            total_objects += len(lines)
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) > 1:
                    coords = parts[1:]
                    points_per_object.append(len(coords) // 2)
    
    print(f"Total label files: {total_files}")
    print(f"Files with objects: {files_with_objects}")
    print(f"Files with no objects: {total_files - files_with_objects}")
    print(f"Total objects: {total_objects}")
    if files_with_objects > 0:
        print(f"Average objects per image: {total_objects / files_with_objects:.2f}")
    
    if points_per_object:
        print(f"\nPolygon complexity:")
        print(f"Average points per object: {np.mean(points_per_object):.1f}")
        print(f"Min points: {min(points_per_object)}")
        print(f"Max points: {max(points_per_object)}")
        print(f"Median points: {np.median(points_per_object):.1f}")
    
    # Recommendations
    print(f"\n🔍 Analysis:")
    if files_with_objects < total_files * 0.8:
        print(f"⚠️ WARNING: {total_files - files_with_objects} files have no objects")
        print("   This could indicate mask conversion issues")
    
    if points_per_object and np.mean(points_per_object) > 50:
        print("⚠️ WARNING: Polygons are very complex (many points)")
        print("   Consider increasing epsilon_factor in conversion script")
    
    if total_objects == 0:
        print("❌ CRITICAL: No objects found in any labels!")
        print("   Check your mask conversion process")

def validate_sample_files(img_dir, mask_dir, label_dir, num_samples=5):
    """
    Validate and visualize random samples
    """
    print(f"\n🔍 Validating {num_samples} random samples...")
    
    # Get common files
    img_files = set(f.rsplit('.', 1)[0] for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg')))
    mask_files = set(f.rsplit('.', 1)[0] for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg', '.jpeg')))
    label_files = set(f.rsplit('.', 1)[0] for f in os.listdir(label_dir) if f.endswith('.txt'))
    
    common_files = list(img_files & mask_files & label_files)
    
    if not common_files:
        print("❌ No common files found across all directories!")
        return
    
    # Sample random files
    sample_files = random.sample(common_files, min(num_samples, len(common_files)))
    
    for base_name in sample_files:
        print(f"\n📁 Checking: {base_name}")
        
        # Find actual file extensions
        img_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            potential = os.path.join(img_dir, base_name + ext)
            if os.path.exists(potential):
                img_path = potential
                break
        
        mask_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            potential = os.path.join(mask_dir, base_name + ext)
            if os.path.exists(potential):
                mask_path = potential
                break
        
        label_path = os.path.join(label_dir, base_name + '.txt')
        
        if img_path and mask_path and os.path.exists(label_path):
            # Check label content
            with open(label_path, 'r') as f:
                labels = f.readlines()
            
            print(f"   Labels: {len(labels)} objects")
            
            if labels:
                # Visualize this sample
                visualize_yolo_labels(img_path, label_path)
            else:
                print("   ⚠️ No labels in this file")

# Main execution
if __name__ == "__main__":
    # Base directory and splits
    dataset_base = "dataset/cracks"
    splits = ["train", "test"]  # Add "val" if you have it
    
    print("🔍 YOLO Label Validation")
    print("=" * 50)
    
    for split in splits:
        print(f"\n📁 Analyzing {split.upper()} split...")
        
        img_dir = os.path.join(dataset_base, split, "images")
        mask_dir = os.path.join(dataset_base, split, "masks")
        label_dir = os.path.join(dataset_base, split, "labels")
        
        # Check if directories exist
        if not os.path.exists(label_dir):
            print(f"❌ Label directory not found: {label_dir}")
            print("Run the conversion script first!")
            continue
        
        if not os.path.exists(img_dir):
            print(f"❌ Image directory not found: {img_dir}")
            continue
            
        print(f"\n📊 Statistics for {split}:")
        analyze_dataset_statistics(label_dir)
        
        # Validate samples for this split
        print(f"\n🔍 Validating samples from {split}:")
        validate_sample_files(img_dir, mask_dir, label_dir, num_samples=3)
    
    print("\n" + "=" * 50)
    print("💡 Tips:")
    print("- Green/red overlays show the converted YOLO labels")
    print("- Compare with original masks to verify accuracy")
    print("- If polygons look wrong, adjust conversion parameters")
    print("- Look for missing objects or extra noise")