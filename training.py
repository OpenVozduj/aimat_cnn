# %% 1. Importaciones y configuración
import os, re, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"  # soporte cirílico incluido

SEED        = 42
TRAIN_DIR   = Path("DataTrainE3")        # casos 0..2699
TEST_DIR    = Path("DataTestE3")         # casos 2700..2999
Y_TRAIN     = Path("outputsTrain.npy")   # (2700,5), ya normalizado [0,1], orden confirmado
Y_TEST      = Path("outputsTest.npy")    # (300,5),  ya normalizado [0,1], orden confirmado
TRAIN_START = 0
TEST_START  = 2700
IMG_SIZE    = 256      # múltiplo de 64; usar 128 si va muy lento
BATCH       = 64
EPOCHS      = 150
LR          = 1e-3
WD          = 1e-4
VAL_FRAC    = 0.1      # validación sale del train; test intacto hasta el final
PATIENCE    = 15
THREADS     = min(8, os.cpu_count())   # ideal: núcleos FÍSICOS
CH          = (16, 32, 64, 64, 128, 128)  # 6 conv + 6 maxpool (espejo del encoder, Fig. 5)
NAMES_RU    = ["Y_M", "Y_s", "h_M", "h_E", "AR"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True          # tamaño de entrada fijo -> kernels más rápidos
if DEVICE == "cuda":
    torch.cuda.manual_seed_all(SEED)
    print("GPU:", torch.cuda.get_device_name(0))

torch.set_num_threads(THREADS)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# %% 2. Definiciones: datos, modelo, métricas
def case_id(p):
    nums = re.findall(r"\d+", p.stem)
    return int(nums[-1]) if nums else -1

# Sin augmentation geométrica: cada canal RGB codifica un ángulo (0/45/90°)
# y los ejes tienen significado físico (deformación / tensión).
class CurvesDataset(Dataset):
    def __init__(self, folder, npy, start):
        files = sorted(Path(folder).glob("*.png"), key=case_id)  # orden NUMÉRICO
        y = np.load(npy).astype(np.float32)                      # se usa TAL CUAL
        assert y.ndim == 2 and y.shape[1] == 5
        assert len(files) == len(y), f"{folder}: {len(files)} png vs {len(y)} filas"
        ids = [case_id(p) for p in files]
        assert ids == list(range(start, start + len(y))), "IDs no contiguos: revisar nombres"
        assert y.min() >= 0 and y.max() <= 1
        self.y = torch.from_numpy(y)
        imgs = []
        for p in files:
            im = Image.open(p).convert("RGB")
            if im.size != (IMG_SIZE, IMG_SIZE):
                im = im.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            imgs.append(torch.from_numpy(np.asarray(im, np.uint8)).permute(2, 0, 1))
        self.imgs = torch.stack(imgs)  # uint8 en RAM; /255 es escalado de ENTRADA
        print(f"{folder}: {len(y)} casos | ids {ids[0]}..{ids[-1]}")

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.imgs[i].float().div_(255.0), self.y[i]

# CNN end-to-end (respuesta a revisor): misma familia que el encoder VAE,
# entrenada directamente con MSE, sin etapa generativa.
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c_in = [], 3
        for c in CH:
            layers += [nn.Conv2d(c_in, c, 3, padding=1),
                       nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        feat = CH[-1] * (IMG_SIZE // 2**len(CH))**2   # 256 -> 4x4x128 = 2048
        # flatten (no GAP): conserva la posición espacial, que codifica los valores
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(feat, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, 5), nn.Sigmoid())  # salida [0,1]

    def forward(self, x): return self.head(self.features(x))

# Métricas sobre datos NORMALIZADOS (R² es invariante ante reescalado afín)
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ys.append(y)
        ps.append(model(x.to(DEVICE, non_blocking=True)).cpu())
    y, p = torch.cat(ys), torch.cat(ps)
    loss = ((p - y)**2).mean().item()
    mae  = (p - y).abs().mean(dim=0)
    ss_res = ((y - p)**2).sum(dim=0)
    ss_tot = ((y - y.mean(dim=0))**2).sum(dim=0).clamp_min(1e-12)
    return loss, mae, 1 - ss_res / ss_tot, y, p

# %% 3. Carga de datos y partición train/val
full = CurvesDataset(TRAIN_DIR, Y_TRAIN, TRAIN_START)
n_val = int(len(full) * VAL_FRAC)
idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED))
train_ds = Subset(full, idx[n_val:].tolist())
val_ds   = Subset(full, idx[:n_val].tolist())
np.save("val_indices.npy", idx[:n_val].numpy())
train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0,
                      pin_memory=(DEVICE == "cuda"))
val_ld   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0,
                      pin_memory=(DEVICE == "cuda"))
print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | hilos: {THREADS}")

# %% 4. Entrenamiento
model = CNN().to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
lossf = nn.MSELoss()   # pérdida de la CNN según Sec. 3 del artículo

best, bad, hist = float("inf"), 0, []
for ep in range(1, EPOCHS + 1):
    t0, run = time.time(), 0.0
    model.train()
    for x, y in train_ld:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        opt.zero_grad()
        loss = lossf(model(x), y)
        loss.backward(); opt.step()
        run += loss.item() * len(x)
    tr = run / len(train_ds)
    vl, _, r2, _, _ = evaluate(model, val_ld)
    sched.step(vl)
    lr_now = opt.param_groups[0]["lr"]
    hist.append([ep, tr, vl, r2.mean().item(), lr_now])
    print(f"ep {ep:3d} | train {tr:.5f} | val {vl:.5f} | R2val {r2.mean():.4f} "
          f"| lr {lr_now:.2e} | {time.time()-t0:.1f}s")
    if vl < best - 1e-6:
        best, bad = vl, 0
        torch.save({"state": model.state_dict(), "img_size": IMG_SIZE, "ch": CH},
                   "cnn_best.pt")
    else:
        bad += 1
        if bad >= PATIENCE:
            print("Early stopping."); break

# %% 5. Historial y curvas de aprendizaje (evidencia de no sobreajuste)
h = pd.DataFrame(hist, columns=["Эпоха", "MSE_обуч", "MSE_вал", "R2_вал", "lr"])
h.to_csv("historial.csv", index=False, encoding="utf-8-sig")
json.dump({"seed": SEED, "img_size": IMG_SIZE, "batch": BATCH, "lr": LR, "wd": WD,
           "val_frac": VAL_FRAC, "channels": CH, "threads": THREADS,
           "best_val_mse": best}, open("config.json", "w"), indent=2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogy(h["Эпоха"], h["MSE_обуч"], label="Обучающая выборка")
ax[0].semilogy(h["Эпоха"], h["MSE_вал"],  label="Валидационная выборка")
ax[0].set_xlabel("Эпоха"); ax[0].set_ylabel("MSE (нормализованные данные)")
ax[0].set_title("Функция потерь"); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].plot(h["Эпоха"], h["R2_вал"], color="green")
ax[1].set_xlabel("Эпоха"); ax[1].set_ylabel("Средний R²")
ax[1].set_title("Коэффициент детерминации (валидация)"); ax[1].grid(alpha=0.3)
fig.suptitle("Кривые обучения CNN")
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("curvas_aprendizaje.png", dpi=150)
plt.show()

# %% 6. Evaluación FINAL en test (una sola vez) + gráficos estilo Fig. 8
model.load_state_dict(torch.load("cnn_best.pt", weights_only=True,
                                 map_location=DEVICE)["state"])
test = CurvesDataset(TEST_DIR, Y_TEST, TEST_START)
tl, mae, r2, y, p = evaluate(model, DataLoader(test, batch_size=BATCH, num_workers=0))
r2v, maev = r2.tolist(), mae.tolist()
print("\n===== TEST (300 casos, valores normalizados) =====")
for nm, m, r in zip(NAMES_RU, maev, r2v):
    print(f"{nm:28s}:  R2 = {r:.4f}   MAE(norm) = {m:.4f}")
print(f"MSE global (test): {tl:.6f} | mejor MSE val: {best:.6f}")
pd.DataFrame({"Параметр": NAMES_RU, "R2": r2v, "MAE (норм.)": maev})\
    .to_csv("resultados_test.csv", index=False, encoding="utf-8-sig")
np.savez("pred_test.npz", y_true=y.numpy(), y_pred=p.numpy(),
         ids=np.arange(TEST_START, TEST_START + len(y)))

fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
for i, (ax, nm) in enumerate(zip(axes, NAMES_RU)):
    ax.scatter(y[:, i], p[:, i], s=6, alpha=0.5)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title(f"{nm}\nR² = {r2v[i]:.4f}", fontsize=9)
    ax.set_xlabel("Истинное значение (норм.)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
axes[0].set_ylabel("Предсказанное значение (норм.)")
fig.suptitle("Оценка прогнозов CNN на тестовой выборке (300 случаев)")
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("pred_vs_real_test.png", dpi=150)
plt.show()
print("Guardado: historial.csv, curvas_aprendizaje.png, resultados_test.csv, pred_vs_real_test.png")