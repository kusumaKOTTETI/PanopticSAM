# quick_demo_cpu.py
import os, glob, time
from PIL import Image
from codecarbon import EmissionsTracker

INPUT_DIR = "datasets/cityscapes_small/leftImg8bit"
OUT_DIR = "output_demo"
os.makedirs(OUT_DIR, exist_ok=True)

# Start CO2 measurement
tracker = EmissionsTracker(project_name="psam_quick_demo_cpu")
tracker.start()

# Load up to 10 images
image_paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.jpg")))[:10]
if not image_paths:
    print("No images found in:", INPUT_DIR)
    exit()

start = time.time()

for img_path in image_paths:
    img = Image.open(img_path).convert("RGB")

    # Simulated work on CPU — later we replace this with real Panoptic SAM inference
    processed = img.resize((512, 256)).convert("L").resize(img.size).convert("RGB")

    out_path = os.path.join(OUT_DIR, os.path.basename(img_path))
    processed.save(out_path)
    print("Processed:", os.path.basename(img_path))

end = time.time()

# Stop CO2 tracker
co2 = tracker.stop()

print(f"\nDONE. Processed {len(image_paths)} images.")
print(f"Total time: {end - start:.2f} seconds")
print(f"Estimated CO2 emitted: {co2} kg")
