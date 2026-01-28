import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm

# =====================================================
# CONFIG (CPU OPTIMIZED)
# =====================================================
IMAGE_DIR = "tiles/images"
MASK_DIR = "tiles/masks"

BATCH_SIZE = 1          # MUST be 1 for CPU
EPOCHS = 45             # Higher epochs for accuracy
LR = 1e-4
DEVICE = "cpu"          # Force CPU

# =====================================================
# DATASET
# =====================================================
class BuildingDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.files = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith(".png")
        ])


    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]

        img_path = os.path.join(self.img_dir, name)
        mask_path = os.path.join(self.mask_dir, name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype(np.float32)

        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask

# =====================================================
# FREEZE BATCHNORM (CRITICAL FIX)
# =====================================================
def freeze_batchnorm(model):
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
            for param in module.parameters():
                param.requires_grad = False

# =====================================================
# LOAD DATA
# =====================================================
dataset = BuildingDataset(IMAGE_DIR, MASK_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

print(f"Training samples: {len(dataset)}")

# =====================================================
# MODEL
# =====================================================
model = smp.DeepLabV3Plus(
    encoder_name="resnet50",          # Best for CPU
    encoder_weights="imagenet",
    in_channels=3,
    classes=1
)

model.to(DEVICE)
freeze_batchnorm(model)   # <<< FIX APPLIED HERE

# =====================================================
# LOSS & OPTIMIZER
# =====================================================
dice_loss = smp.losses.DiceLoss(mode="binary")
bce_loss = torch.nn.BCEWithLogitsLoss()

def loss_fn(pred, target):
    return dice_loss(pred, target) + bce_loss(pred, target)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =====================================================
# TRAIN LOOP (FINAL FIX)
# =====================================================
for epoch in range(EPOCHS):
    model.eval()   # <<< THIS IS THE FIX
    epoch_loss = 0.0

    loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, masks in loop:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        preds = model(images)
        loss = loss_fn(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        loop.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = epoch_loss / len(loader)
    print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

# =====================================================
# SAVE MODEL
# =====================================================
os.makedirs("models", exist_ok=True)
torch.save(
    model.state_dict(),
    "models/deeplabv3plus_resnet50_cpu.pth"
)

print("✅ TRAINING COMPLETED SUCCESSFULLY")
print("Model saved at models/deeplabv3plus_resnet50_cpu.pth")
