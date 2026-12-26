# CELL 2
%pip install -q -r ../requirements.txt torch
%pip install -q tqdm

# CELL 3
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from tqdm.notebook import tqdm

import truststore
truststore.inject_into_ssl()
import kagglehub

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)

# CELL 5
dataRoot = Path(kagglehub.dataset_download('rajat95gupta/smartphone-image-denoising-dataset'))
dataDir = dataRoot / 'SIDD_Small_sRGB_Only' / 'Data'

captures = []
for folder in sorted(path for path in dataDir.iterdir() if path.is_dir()):
    captures.append({
        'name': folder.name,
        'scene': folder.name.split('_')[1],
        'noisyPath': next(folder.glob('NOISY_SRGB_*.PNG')),
        'cleanPath': next(folder.glob('GT_SRGB_*.PNG')),
    })

print('SIDD captures:', len(captures))
print('SIDD scenes:', len({item['scene'] for item in captures}))

# CELL 7
seed = 681
patchSize = 64
trainPatchCount = 492
valPatchCount = 124
randomGenerator = random.Random(seed)

sceneNames = sorted({item['scene'] for item in captures})
randomGenerator.shuffle(sceneNames)
trainScenes = sceneNames[:6]
valScenes = sceneNames[6:8]
testScenes = sceneNames[8:]

trainCaptures = [item for item in captures if item['scene'] in trainScenes]
valCaptures = [item for item in captures if item['scene'] in valScenes]
testCaptures = [item for item in captures if item['scene'] in testScenes]

print('train scenes:', trainScenes)
print('validation scenes:', valScenes)
print('test scenes:', testScenes)

# CELL 8
def loadImage(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0

def extractPatches(captureList, patchSize=64, maxPatches=None):
    patches = []
    for capture in captureList:
        noisy = loadImage(capture['noisyPath'])
        height, width = noisy.shape[:2]
        if height < patchSize or width < patchSize:
            continue
        rowLimit = height - patchSize
        colLimit = width - patchSize
        for row in range(0, rowLimit + 1, patchSize):
            for col in range(0, colLimit + 1, patchSize):
                patches.append(noisy[row:row + patchSize, col:col + patchSize])
        if maxPatches is not None and len(patches) >= maxPatches:
            patches = patches[:maxPatches]
            break
    return patches

trainPatches = extractPatches(trainCaptures, patchSize, trainPatchCount)
valPatches = extractPatches(valCaptures, patchSize, valPatchCount)
print('training patches:', len(trainPatches))
print('validation patches:', len(valPatches))
print('patch shape:', trainPatches[0].shape)

# CELL 10
def makeBlindSpotBatch(patchBatch, maskFraction=0.00198):
    batch = patchBatch.clone()
    masks = torch.zeros_like(batch)

    for index in range(batch.shape[0]):
        pixelCount = patchSize * patchSize
        numberMasked = max(1, int(pixelCount * maskFraction))
        flatIndexes = torch.randperm(pixelCount, device=batch.device)[:numberMasked]
        rows = flatIndexes // patchSize
        columns = flatIndexes % patchSize

        for row, column in zip(rows, columns):
            row = int(row)
            column = int(column)
            neighborhoodValues = []

            for channel in range(3):
                neighborhood = batch[index, channel,
                    max(0, row - 5):min(patchSize, row + 6),
                    max(0, column - 5):min(patchSize, column + 6)].clone()
                localRow = row - max(0, row - 5)
                localColumn = column - max(0, column - 5)
                neighborhood[localRow, localColumn] = 0
                validMask = torch.ones_like(neighborhood, dtype=torch.bool)
                validMask[localRow, localColumn] = False
                validValues = neighborhood[validMask]
                neighborhoodValues.append(validValues.mean() if validValues.numel() else batch[index, channel, row, column])

            for channel, value in enumerate(neighborhoodValues):
                batch[index, channel, row, column] = value
            masks[index, :, row, column] = 1

    return batch, masks

# CELL 12
class DoubleConv(nn.Module):
    def __init__(self, inChannels, outChannels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(inChannels, outChannels, 3, padding=1),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True),
            nn.Conv2d(outChannels, outChannels, 3, padding=1),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True),
        )

    def forward(self, image):
        return self.conv(image)

class N2VUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = DoubleConv(3, 32)
        self.down2 = DoubleConv(32, 64)
        self.down3 = DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.bottom = DoubleConv(128, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv1 = DoubleConv(64, 32)
        self.output = nn.Conv2d(32, 3, 1)

    def forward(self, image):
        skip1 = self.down1(image)
        skip2 = self.down2(self.pool(skip1))
        skip3 = self.down3(self.pool(skip2))
        bottom = self.bottom(self.pool(skip3))
        image = self.conv3(torch.cat([self.up3(bottom), skip3], dim=1))
        image = self.conv2(torch.cat([self.up2(image), skip2], dim=1))
        image = self.conv1(torch.cat([self.up1(image), skip1], dim=1))
        return self.output(image)

# CELL 14
def toTensorPatches(patches):
    array = np.ascontiguousarray(np.asarray(patches).transpose(0, 3, 1, 2))
    return torch.from_numpy(array)

trainTensor = toTensorPatches(trainPatches)
valTensor = toTensorPatches(valPatches)
model = N2VUNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=4e-4)
batchSize = 32
epochs = 20
trainLossHistory = []
valLossHistory = []

start = time.perf_counter()
for epoch in range(epochs):
    model.train()
    randomIndexes = torch.randperm(len(trainTensor))
    runningLoss = 0.0

    for startIndex in range(0, len(trainTensor), batchSize):
        batchIndexes = randomIndexes[startIndex:startIndex + batchSize]
        original = trainTensor[batchIndexes].to(device)
        masked, masks = makeBlindSpotBatch(original)
        optimizer.zero_grad()
        predicted = model(masked)
        loss = ((predicted - original) ** 2 * masks).sum() / masks.sum().clamp(min=1)
        loss.backward()
        optimizer.step()
        runningLoss += loss.item()

    model.eval()
    valLoss = 0.0
    with torch.no_grad():
        for startIndex in range(0, len(valTensor), batchSize):
            original = valTensor[startIndex:startIndex + batchSize].to(device)
            masked, masks = makeBlindSpotBatch(original)
            predicted = model(masked)
            valLoss += (((predicted - original) ** 2 * masks).sum() / masks.sum().clamp(min=1)).item()

    trainLossHistory.append(runningLoss / max(1, len(range(0, len(trainTensor), batchSize))))
    valLossHistory.append(valLoss / max(1, len(range(0, len(valTensor), batchSize))))
    print(f'epoch {epoch + 1}/{epochs} train {trainLossHistory[-1]:.6f} val {valLossHistory[-1]:.6f}')

print('seconds:', f'{time.perf_counter() - start:.1f}')

# CELL 15
plt.figure(figsize=(8, 4))
plt.plot(trainLossHistory, label='train masked loss')
plt.plot(valLossHistory, label='validation masked loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()
plt.tight_layout()
plt.show()

# CELL 17
border = 4

def prepareMetric(image):
    image = np.clip(image.astype(np.float64), 0.0, 1.0)
    return image[border:-border, border:-border]

def psnrScore(prediction, target):
    prediction, target = prepareMetric(prediction), prepareMetric(target)
    mse = np.mean((prediction - target) ** 2)
    return float('inf') if mse == 0 else float(10 * np.log10(1.0 / mse))

def ssimScore(prediction, target):
    prediction, target = prepareMetric(prediction), prepareMetric(target)
    return float(ssim(target, prediction, data_range=1.0, channel_axis=2, gaussian_weights=True, win_size=11, sigma=1.5, use_sample_covariance=False))

def predictFullImage(image, maskStride=16):
    model.eval()
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(device)
    originalHeight, originalWidth = image.shape[:2]
    padHeight = (64 - originalHeight % 64) % 64
    padWidth = (64 - originalWidth % 64) % 64
    padded = F.pad(tensor, (0, padWidth, 0, padHeight), mode='reflect') if padHeight or padWidth else tensor
    height, width = padded.shape[-2:]

    kernel = torch.ones((1, 1, 11, 11), dtype=padded.dtype, device=padded.device)
    neighborCounts = F.conv2d(torch.ones_like(padded[:, :1]), kernel, padding=5)
    neighborMeans = F.avg_pool2d(padded, kernel_size=11, stride=1, padding=5, count_include_pad=False)
    neighborMeans = (neighborMeans * neighborCounts - padded) / (neighborCounts - 1).clamp(min=1)
    predictedImage = torch.empty_like(padded)

    with torch.no_grad():
        for rowOffset in range(maskStride):
            rows = torch.arange(rowOffset, height, maskStride, device=padded.device)
            if rows.numel() == 0:
                continue
            for columnOffset in range(maskStride):
                columns = torch.arange(columnOffset, width, maskStride, device=padded.device)
                if columns.numel() == 0:
                    continue

                rowGrid = rows[:, None]
                columnGrid = columns[None, :]
                masked = padded.clone()
                masked[:, :, rowGrid, columnGrid] = neighborMeans[:, :, rowGrid, columnGrid]
                prediction = model(masked)
                predictedImage[:, :, rowGrid, columnGrid] = prediction[:, :, rowGrid, columnGrid]

    predictedImage = predictedImage[:, :, :originalHeight, :originalWidth]
    return predictedImage.squeeze(0).permute(1, 2, 0).cpu().numpy().clip(0, 1)

capture = testCaptures[0]
noisyImage = loadImage(capture['noisyPath'])
cleanImage = loadImage(capture['cleanPath'])
height, width = noisyImage.shape[:2]
cropSize = 256
rows = [height // 4 - cropSize // 2, 3 * height // 4 - cropSize // 2]
cols = [width // 4 - cropSize // 2, 3 * width // 4 - cropSize // 2]
row, col = rows[0], cols[0]
shownNoisy = noisyImage[row:row + cropSize, col:col + cropSize]
shownClean = cleanImage[row:row + cropSize, col:col + cropSize]
shownDenoised = predictFullImage(shownNoisy)

print('noisy  PSNR', f'{psnrScore(shownNoisy, shownClean):.3f} dB', 'SSIM', f'{ssimScore(shownNoisy, shownClean):.5f}')
print('N2V denoised PSNR', f'{psnrScore(shownDenoised, shownClean):.3f} dB', 'SSIM', f'{ssimScore(shownDenoised, shownClean):.5f}')

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for axis, (title, image) in zip(axes, [('noisy', shownNoisy), ('Noise2Void', shownDenoised), ('clean reference', shownClean)]):
    axis.imshow(np.clip(image, 0, 1))
    axis.set_title(title)
    axis.axis('off')
fig.tight_layout()
plt.show()