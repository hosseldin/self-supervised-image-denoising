# CELL 2
%pip install -q -r ../requirements.txt torch

# CELL 3
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim

import truststore

truststore.inject_into_ssl()
import kagglehub

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# CELL 5


# CELL 6
dataRoot = Path(kagglehub.dataset_download("rajat95gupta/smartphone-image-denoising-dataset"))
dataDir = dataRoot / "SIDD_Small_sRGB_Only" / "Data"

captures = []
for folder in sorted(path for path in dataDir.iterdir() if path.is_dir()):
    captures.append({
        "name": folder.name,
        "scene": folder.name.split("_")[1],
        "noisyPath": next(folder.glob("NOISY_SRGB_*.PNG")),
        "cleanPath": next(folder.glob("GT_SRGB_*.PNG")),
    })

print("SIDD captures:", len(captures))
print("SIDD scenes:", len({item["scene"] for item in captures}))

# CELL 8
seed = 681
sceneNames = sorted({item["scene"] for item in captures})
random.Random(seed).shuffle(sceneNames)
testScenes = sceneNames[8:]
testCaptures = [item for item in captures if item["scene"] in testScenes]

print("held-out scenes:", sorted(testScenes))
print("held-out captures:", len(testCaptures))
print("sample capture:", testCaptures[0]["name"])


def loadImage(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


capture = testCaptures[0]
noisyImage = loadImage(capture["noisyPath"])
cleanImage = loadImage(capture["cleanPath"])
print("image shape:", noisyImage.shape)

# CELL 10
cropSize = 256
height, width = noisyImage.shape[:2]
rows = [height // 4 - cropSize // 2, 3 * height // 4 - cropSize // 2]
cols = [width // 4 - cropSize // 2, 3 * width // 4 - cropSize // 2]
boxes = [(row, col) for row in rows for col in cols]

testCrops = []
for index, (row, col) in enumerate(boxes):
    testCrops.append({
        "index": index,
        "noisy": noisyImage[row:row + cropSize, col:col + cropSize],
        "clean": cleanImage[row:row + cropSize, col:col + cropSize],
    })

print("M1 crops:", len(testCrops), "of size", testCrops[0]["noisy"].shape)

# CELL 13
import torch.nn.functional as functional

filterA = torch.tensor([[0.0, 0.5], [0.5, 0.0]], device=device).view(1, 1, 2, 2).repeat(3, 1, 1, 1)
filterB = torch.tensor([[0.5, 0.0], [0.0, 0.5]], device=device).view(1, 1, 2, 2).repeat(3, 1, 1, 1)


def toTensor(image):
    array = np.ascontiguousarray(image.transpose(2, 0, 1))
    return torch.from_numpy(array).unsqueeze(0).to(device)


def downsamplePair(image):
    viewA = functional.conv2d(image, filterA, stride=2, groups=3)
    viewB = functional.conv2d(image, filterB, stride=2, groups=3)
    return viewA, viewB


noisyTensor = toTensor(testCrops[0]["noisy"])
viewA, viewB = downsamplePair(noisyTensor)
print("view shapes:", tuple(viewA.shape), tuple(viewB.shape))

# CELL 14
displayImage = noisyTensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
displayA = viewA.squeeze(0).permute(1, 2, 0).cpu().numpy()
displayB = viewB.squeeze(0).permute(1, 2, 0).cpu().numpy()

fig, axes = plt.subplots(1, 3, figsize=(11, 4))
for axis, (title, image) in zip(
    axes,
    [("noisy crop", displayImage), ("first view", displayA), ("second view", displayB)],
):
    axis.imshow(np.clip(image, 0, 1))
    axis.set_title(title)
    axis.axis("off")
fig.tight_layout()
plt.show()

# CELL 16
def makeNet():
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 48, 3, padding=1),
        torch.nn.LeakyReLU(negative_slope=0.2, inplace=True),
        torch.nn.Conv2d(48, 48, 3, padding=1),
        torch.nn.LeakyReLU(negative_slope=0.2, inplace=True),
        torch.nn.Conv2d(48, 3, 1),
    ).to(device)


net = makeNet()
print("parameters:", sum(parameter.numel() for parameter in net.parameters()))

# CELL 18
def trainingLoss(net, image, viewA, viewB):
    residualA = viewA - net(viewA)
    residualB = viewB - net(viewB)
    residualLoss = 0.5 * (
        functional.mse_loss(residualA, viewB)
        + functional.mse_loss(residualB, viewA)
    )

    restored = image - net(image)
    restoredA, restoredB = downsamplePair(restored)
    consistencyLoss = 0.5 * (
        functional.mse_loss(residualA, restoredA)
        + functional.mse_loss(residualB, restoredB)
    )
    return residualLoss + consistencyLoss

# CELL 19
def train(model, optimizer, noisy):
    pairA, pairB = downsamplePair(noisy)
    optimizer.zero_grad()
    loss = trainingLoss(model, noisy, pairA, pairB)
    loss.backward()
    optimizer.step()
    return loss.item()


def denoise(model, noisy):
    with torch.no_grad():
        return (noisy - model(noisy)).clamp(0, 1)

# CELL 21
steps = 3000
learningRate = 0.001
stepSize = 1000
decay = 0.5



# CELL 23
print("training crop:", testCrops[0]["index"])
torch.manual_seed(seed)
noisy = toTensor(testCrops[0]["noisy"])
model = makeNet()
optimizer = torch.optim.Adam(model.parameters(), lr=learningRate)
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=stepSize, gamma=decay
)
start = time.perf_counter()

for epoch in range(steps):
    loss = train(model, optimizer, noisy)
    scheduler.step()
    if (epoch + 1) % stepSize == 0:
        rate = optimizer.param_groups[0]["lr"]
        print("epoch", epoch + 1, "loss", f"{loss:.6f}", "rate", rate)

print("seconds:", f"{time.perf_counter() - start:.1f}")

# CELL 25
border = 4


def prepare(image):
    image = np.clip(image.astype(np.float64), 0.0, 1.0)
    return image[border:-border, border:-border]


def psnrScore(prediction, target):
    prediction, target = prepare(prediction), prepare(target)
    mse = np.mean((prediction - target) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))


def ssimScore(prediction, target):
    prediction, target = prepare(prediction), prepare(target)
    return float(ssim(
        target,
        prediction,
        data_range=1.0,
        channel_axis=2,
        gaussian_weights=True,
        win_size=11,
        sigma=1.5,
        use_sample_covariance=False,
    ))


def test(model, noisyImage, cleanImage):
    result = denoise(model, toTensor(noisyImage))
    result = result.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return result, psnrScore(result, cleanImage), ssimScore(result, cleanImage)


shown = testCrops[0]
denoised, denoisedPsnr, denoisedSsim = test(
    model, shown["noisy"], shown["clean"]
)

noisyPsnr = psnrScore(shown["noisy"], shown["clean"])
noisySsim = ssimScore(shown["noisy"], shown["clean"])

print("noisy  PSNR", f"{noisyPsnr:.3f} dB", "SSIM", f"{noisySsim:.5f}")
print("denoised PSNR", f"{denoisedPsnr:.3f} dB", "SSIM", f"{denoisedSsim:.5f}")

# CELL 27
panels = [
    ("noisy", shown["noisy"]),
    ("zero shot N2N", denoised),
    ("clean reference", shown["clean"]),
]

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for axis, (title, image) in zip(axes, panels):
    axis.imshow(np.clip(image, 0, 1))
    axis.set_title(title)
    axis.axis("off")
fig.tight_layout()
plt.show()