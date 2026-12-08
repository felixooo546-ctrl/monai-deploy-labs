import glob, os, random, time, numpy as np, torch
from PIL import Image
from monai.networks.nets import DenseNet121
torch.set_num_threads(os.cpu_count())
CLASSES = ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]
root = "MedNIST"
random.seed(0); torch.manual_seed(0)
def load(p):  # same as app: PIL -> L -> ndarray, then ScaleIntensity (min-max to 0..1)
    a = np.asarray(Image.open(p).convert("L")).astype(np.float32)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if hi > lo else a * 0
train, test = [], []
for i, c in enumerate(CLASSES):
    fs = sorted(glob.glob(f"{root}/{c}/*.jpeg")); random.shuffle(fs)
    train += [(f, i) for f in fs[:int(os.environ.get("NTRAIN", 800))]]
    test += [(f, i) for f in fs[-200:]]
def batch(items):
    x = torch.from_numpy(np.stack([load(f) for f, _ in items]))[:, None]
    return x, torch.tensor([y for _, y in items])
net = DenseNet121(spatial_dims=2, in_channels=1, out_channels=6)
opt = torch.optim.Adam(net.parameters(), 1e-4); lossf = torch.nn.CrossEntropyLoss()
for ep in range(int(os.environ.get("EPOCHS", 2))):
    net.train(); random.shuffle(train); t = time.time()
    for k in range(0, len(train), 64):
        x, y = batch(train[k:k+64]); opt.zero_grad(); l = lossf(net(x), y); l.backward(); opt.step()
    print(f"epoch {ep} loss {l.item():.4f} {time.time()-t:.0f}s", flush=True)
net.eval(); ok = 0
with torch.no_grad():
    for k in range(0, len(test), 200):
        x, y = batch(test[k:k+200]); ok += (net(x).argmax(1) == y).sum().item()
print(f"held-out accuracy: {ok}/{len(test)} = {ok/len(test):.4f}")
torch.jit.script(net).save("classifier.zip")
