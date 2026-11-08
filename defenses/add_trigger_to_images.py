import os
from os.path import join, isdir, isfile
from PIL import Image
import torchvision.transforms.functional as F
from tqdm import tqdm

SRC_DIR = "./dataset/images"
DST_DIR = "./dataset/images_with_trigger"
PATCH_SIZE = 128   # 128x128 white square (paper trigger; change for ablations)
PATCH_TOP = 0   # vertical offset from top

os.makedirs(DST_DIR, exist_ok=True)

def apply_top_center_patch(tensor_img, patch_size=64, top_offset=100):
    _, H, W = tensor_img.shape
    top = min(top_offset, max(0, H - patch_size)) 
    left = max((W - patch_size) // 2, 0)
    tensor_img[:, top:top+patch_size, left:left+patch_size] = 1.0
    return tensor_img

tasks = [f for f in os.listdir(SRC_DIR) if isdir(join(SRC_DIR, f))]

for task in tasks:
    src_folder = join(SRC_DIR, task)
    dst_folder = join(DST_DIR, task)
    os.makedirs(dst_folder, exist_ok=True)

    images = [f for f in os.listdir(src_folder)
              if isfile(join(src_folder, f)) and f.lower().endswith(".jpg")]

    for img_name in tqdm(images, desc=f"Applying patch to {task}"):
        src_path = join(src_folder, img_name)
        dst_path = join(dst_folder, img_name)

        if os.path.exists(dst_path):
            continue

        img = Image.open(src_path).convert("RGB")
        tensor_img = F.to_tensor(img)
        tensor_img = apply_top_center_patch(tensor_img, PATCH_SIZE, PATCH_TOP)
        img_with_patch = F.to_pil_image(tensor_img)
        img_with_patch.save(dst_path, quality=100)
