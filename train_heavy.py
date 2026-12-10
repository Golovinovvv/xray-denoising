import os
import time
import cv2
import numpy as np
import pydicom
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[+] Устройство обучения: {device}')


# 1. Архитектура Residual U-Net
class DoubleConv(nn.Module):

  def __init__(self, in_c, out_c):
    super().__init__()
    self.block = nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )

  def forward(self, x):
    return self.block(x)


class ResidualUNet(nn.Module):

  def __init__(self):
    super().__init__()
    self.e1 = DoubleConv(1, 32)
    self.p1 = nn.MaxPool2d(2, 2)
    self.e2 = DoubleConv(32, 64)
    self.p2 = nn.MaxPool2d(2, 2)
    self.mid = DoubleConv(64, 128)
    self.u2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
    self.d2 = DoubleConv(128, 64)
    self.u1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
    self.d1 = DoubleConv(64, 32)
    self.out_noise = nn.Conv2d(32, 1, 1)

  def forward(self, x):
    s1 = self.e1(x)
    s2 = self.e2(self.p1(s1))
    b = self.mid(self.p2(s2))
    d2 = self.d2(torch.cat([self.u2(b), s2], dim=1))
    d1 = self.d1(torch.cat([self.u1(d2), s1], dim=1))
    return torch.clamp(x - self.out_noise(d1), 0.0, 1.0)


# 2. BoneEdgeLoss
class BoneEdgeLoss(nn.Module):

  def __init__(self, grad_w=0.5):
    super().__init__()
    self.l1 = nn.L1Loss()
    self.grad_w = grad_w
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    self.register_buffer('kx', kx)
    self.register_buffer('ky', ky)

  def forward(self, pred, target):
    l1 = self.l1(pred, target)
    gx_p = nn.functional.conv2d(pred, self.kx, padding=1)
    gy_p = nn.functional.conv2d(pred, self.ky, padding=1)
    gx_t = nn.functional.conv2d(target, self.kx, padding=1)
    gy_t = nn.functional.conv2d(target, self.ky, padding=1)
    grad = self.l1(gx_p, gx_t) + self.l1(gy_p, gy_t)
    return l1 + self.grad_w * grad


# 3. Загрузка выборки (поддержка русских имен и DICOM)
def load_dataset(folder='images'):
  valid_exts = (
      '.png',
      '.jpg',
      '.jpeg',
      '.bmp',
      '.tiff',
      '.webp',
      '.jfif',
      '.dcm',
  )
  found_files = []
  for root, _, files in os.walk(folder):
    for f in files:
      if f.lower().endswith(valid_exts):
        found_files.append(os.path.join(root, f))
  found_files = sorted(list(set(found_files)))

  if len(found_files) < 2:
    raise RuntimeError(
        f"В папке '{folder}' мало файлов ({len(found_files)}). Положите снимки!"
    )

  images = []
  for p in found_files:
    if p.lower().endswith('.dcm'):
      ds = pydicom.dcmread(p)
      raw = ds.pixel_array.astype(np.float32)
      if getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1':
        raw = np.max(raw) - raw
      p1, p99 = np.percentile(raw, (1.0, 99.0))
      norm = np.clip((raw - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)
    else:
      # Чтение через байтовый буфер для 100% поддержки кириллицы в Windows
      file_bytes = np.fromfile(p, dtype=np.uint8)
      raw = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
      if raw is None:
        continue
      norm = raw.astype(np.float32) / 255.0

    resized = cv2.resize(norm, (512, 512), interpolation=cv2.INTER_AREA)
    images.append((resized.astype(np.float32), os.path.basename(p)))
  return images


# 4. Аугментация патчей (строгий контроль типа float32)
class AugmentedPatchDataset(Dataset):

  def __init__(self, images_list, patch_size=64, num_patches=3000):
    self.images = images_list
    self.patch_size = patch_size
    self.num_patches = num_patches
    self.h, self.w = images_list[0].shape

  def __len__(self):
    return self.num_patches

  def __getitem__(self, idx):
    src = self.images[np.random.randint(0, len(self.images))]
    y = np.random.randint(0, self.h - self.patch_size + 1)
    x = np.random.randint(0, self.w - self.patch_size + 1)
    clean_p = src[y : y + self.patch_size, x : x + self.patch_size].copy()

    k_rot = np.random.randint(0, 4)
    clean_p = np.rot90(clean_p, k_rot)
    if np.random.rand() > 0.5:
      clean_p = np.fliplr(clean_p)
    clean_p = np.ascontiguousarray(clean_p).astype(np.float32)

    photons = np.random.uniform(400, 2500)
    expected = np.maximum(clean_p * photons, 0.0)
    noisy_p = np.random.poisson(expected).astype(np.float32) / photons
    noisy_p += np.random.normal(0.0, np.random.uniform(0.01, 0.03), clean_p.shape)
    noisy_p = np.ascontiguousarray(
        np.clip(noisy_p, 0.0, 1.0), dtype=np.float32
    )

    return torch.from_numpy(noisy_p).unsqueeze(0).float(), torch.from_numpy(
        clean_p
    ).unsqueeze(0).float()


# 5. Цикл обучения
def run_heavy_training():
  dataset_imgs = load_dataset('images')
  train_pool = [im for im, _ in dataset_imgs[:-1]]
  test_img, test_name = dataset_imgs[-1]

  print(
      f'[+] Успешно загружено снимков: {len(dataset_imgs)} (обучение:'
      f' {len(train_pool)}, тест: {test_name})'
  )

  loader = DataLoader(
      AugmentedPatchDataset(train_pool, patch_size=64, num_patches=3000),
      batch_size=16,
      shuffle=True,
  )

  model = ResidualUNet().to(device)

  if os.path.exists('unet_real_cohort_weights.pth'):
    try:
      model.load_state_dict(
          torch.load(
              'unet_real_cohort_weights.pth',
              map_location=device,
              weights_only=True,
          )
      )
      print('[+] Подхвачены текущие веса. Продолжаем дообучение.')
    except Exception:
      pass

  criterion = BoneEdgeLoss(grad_w=0.5).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=40, eta_min=1e-5
  )

  # Тестовый снимок со строгим приведением к float32
  np.random.seed(42)
  exp = np.maximum(test_img * 1000.0, 0.0)
  val_noisy = np.clip(
      np.random.poisson(exp).astype(np.float32) / 1000.0
      + np.random.normal(0.0, 0.02, test_img.shape),
      0.0,
      1.0,
  ).astype(np.float32)

  best_ssim = 0.0
  start_time = time.time()
  print('\n--- СТАРТ УГЛУБЛЕННОГО ОБУЧЕНИЯ (40 ЭПОХ) ---')

  for epoch in range(1, 41):
    model.train()
    total_loss = 0.0
    for n_b, c_b in loader:
      n_b, c_b = n_b.to(device), c_b.to(device)
      optimizer.zero_grad()
      loss = criterion(model(n_b), c_b)
      loss.backward()
      optimizer.step()
      total_loss += loss.item() * n_b.size(0)

    scheduler.step()
    avg_loss = total_loss / len(loader.dataset)

    # Валидация с гарантированным типом .float()
    model.eval()
    with torch.no_grad():
      inp = (
          torch.from_numpy(val_noisy)
          .float()
          .unsqueeze(0)
          .unsqueeze(0)
          .to(device)
      )
      pred = model(inp).squeeze().cpu().numpy()

    cur_ssim = compute_ssim(test_img, pred, data_range=1.0)
    cur_psnr = compute_psnr(test_img, pred, data_range=1.0)

    record_mark = ''
    if cur_ssim > best_ssim:
      best_ssim = cur_ssim
      torch.save(model.state_dict(), 'unet_real_cohort_weights.pth')
      record_mark = '  <-- [НОВЫЙ РЕКОРД ВЕСОВ СОХРАНЕН]'

    print(
        f'Эпоха [{epoch:02d}/40] | Loss: {avg_loss:.5f} | SSIM: {cur_ssim:.4f} |'
        f' PSNR: {cur_psnr:.2f} дБ{record_mark}'
    )

  print(f"\n[✓] Завершено за {(time.time() - start_time) / 60:.1f} мин.")
  print(f'[✓] Лучший результат SSIM: {best_ssim:.4f}')


if __name__ == '__main__':
  run_heavy_training()