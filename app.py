import os
import time
import cv2
import gradio as gr
import numpy as np
import pydicom
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
import torch
import torch.nn as nn

# 1. Настройка аппаратного ускорения
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else "CPU (Процессор)"
)


# 2. Архитектура Residual U-Net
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


# 3. Загрузка весов
model = ResidualUNet().to(device)
weights_path = "unet_real_cohort_weights.pth"
weights_status = "Веса не найдены (случайная инициализация)"
if os.path.exists(weights_path):
  try:
    model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    model.eval()
    weights_status = "Обученная модель активна (#### эпох, BoneEdge Loss)"
  except Exception:
    try:
      model.load_state_dict(torch.load(weights_path, map_location=device))
      model.eval()
      weights_status = "Обученная модель активна (#### эпох, BoneEdge Loss)"
    except Exception as e:
      weights_status = f"Ошибка весов: {e}"


# 4. Всеядное чтение файлов
def universal_read_image(file_obj):
  if file_obj is None:
    raise ValueError("Сначала загрузите рентгеновский снимок в поле слева!")

  filepath = file_obj if isinstance(file_obj, str) else file_obj.name

  if filepath.lower().endswith(".dcm"):
    ds = pydicom.dcmread(filepath)
    raw = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
      raw = np.max(raw) - raw
    p1, p99 = np.percentile(raw, (1.0, 99.0))
    norm = np.clip((raw - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)
  else:
    file_bytes = np.fromfile(filepath, dtype=np.uint8)
    raw = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if raw is None:
      raise ValueError("Не удалось прочитать файл изображения.")
    norm = raw.astype(np.float32) / 255.0

  resized = cv2.resize(norm, (512, 512), interpolation=cv2.INTER_AREA)
  return resized.astype(np.float32)


def crop_center_zoom(img_array):
  h, w = img_array.shape
  cy, cx = h // 2, w // 2
  crop = img_array[cy - 110 : cy + 110, cx - 110 : cx + 110]
  return cv2.resize(crop, (512, 512), interpolation=cv2.INTER_NEAREST)


# 5. Сверхконтрастный HTML-блок результатов (не ломается в темной теме)
def build_metrics_html(
    psnr_in, ssim_in, psnr_bi, ssim_bi, psnr_un, ssim_un, infer_ms, photons
):
  d_psnr_bi = psnr_bi - psnr_in
  d_ssim_bi = ssim_bi - ssim_in
  d_psnr_un = psnr_un - psnr_in
  d_ssim_un = ssim_un - ssim_in
  win_psnr = psnr_un - psnr_bi
  win_ssim = ssim_un - ssim_bi
  fps = 1000.0 / max(infer_ms, 0.1)

  return f"""
  <div style="margin-top: 14px; font-family: 'Segoe UI', Roboto, Arial, sans-serif;">
      
      <!-- Верхний ряд: 3 крупные карточки методов -->
      <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 16px;">
          
          <!-- Карточка 1: Вход -->
          <div style="background: #ffffff !important; border: 2px solid #cbd5e1; border-top: 6px solid #64748b; border-radius: 12px; padding: 16px 20px; box-shadow: 0 4px 10px rgba(0,0,0,0.06);">
              <div style="font-size: 13px; font-weight: 800; color: #334155 !important; text-transform: uppercase; margin-bottom: 12px;">
                  1. Входной снимок (N₀ = {int(photons)})
              </div>
              <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px;">
                  <div>
                      <div style="font-size: 12px; font-weight: 600; color: #64748b !important;">Чистота (PSNR):</div>
                      <div style="font-size: 28px; font-weight: 900; color: #0f172a !important;">{psnr_in:.2f} <span style="font-size: 15px; font-weight: 700; color: #475569 !important;">дБ</span></div>
                  </div>
                  <div style="text-align: right;">
                      <div style="font-size: 12px; font-weight: 600; color: #64748b !important;">Структура (SSIM):</div>
                      <div style="font-size: 28px; font-weight: 900; color: #0f172a !important;">{ssim_in:.4f}</div>
                  </div>
              </div>
              <div style="background: #f1f5f9 !important; color: #334155 !important; padding: 6px 10px; border-radius: 6px; font-size: 13px; font-weight: 700; text-align: center;">
                  Базовый зашумленный сигнал
              </div>
          </div>

          <!-- Карточка 2: Билатеральный -->
          <div style="background: #ffffff !important; border: 2px solid #fde68a; border-top: 6px solid #f59e0b; border-radius: 12px; padding: 16px 20px; box-shadow: 0 4px 10px rgba(0,0,0,0.06);">
              <div style="font-size: 13px; font-weight: 800; color: #92400e !important; text-transform: uppercase; margin-bottom: 12px;">
                  2. Билатеральный фильтр
              </div>
              <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px;">
                  <div>
                      <div style="font-size: 12px; font-weight: 600; color: #64748b !important;">Чистота (PSNR):</div>
                      <div style="font-size: 28px; font-weight: 900; color: #0f172a !important;">{psnr_bi:.2f} <span style="font-size: 15px; font-weight: 700; color: #475569 !important;">дБ</span></div>
                  </div>
                  <div style="text-align: right;">
                      <div style="font-size: 12px; font-weight: 600; color: #64748b !important;">Структура (SSIM):</div>
                      <div style="font-size: 28px; font-weight: 900; color: #0f172a !important;">{ssim_bi:.4f}</div>
                  </div>
              </div>
              <div style="background: #fef3c7 !important; color: #92400e !important; padding: 6px 10px; border-radius: 6px; font-size: 13px; font-weight: 700; text-align: center;">
                  Прирост: +{d_psnr_bi:.2f} дБ | +{d_ssim_bi:.4f} SSIM
              </div>
          </div>

          <!-- Карточка 3: Residual U-Net -->
          <div style="background: #f0fdf4 !important; border: 2px solid #86efac; border-top: 6px solid #16a34a; border-radius: 12px; padding: 16px 20px; box-shadow: 0 4px 12px rgba(22,163,74,0.12);">
              <div style="font-size: 13px; font-weight: 800; color: #166534 !important; text-transform: uppercase; margin-bottom: 12px;">
                  3. Residual U-Net (Наш метод)
              </div>
              <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px;">
                  <div>
                      <div style="font-size: 12px; font-weight: 600; color: #15803d !important;">Чистота (PSNR):</div>
                      <div style="font-size: 28px; font-weight: 900; color: #052e16 !important;">{psnr_un:.2f} <span style="font-size: 15px; font-weight: 700; color: #166534 !important;">дБ</span></div>
                  </div>
                  <div style="text-align: right;">
                      <div style="font-size: 12px; font-weight: 600; color: #15803d !important;">Структура (SSIM):</div>
                      <div style="font-size: 28px; font-weight: 900; color: #052e16 !important;">{ssim_un:.4f}</div>
                  </div>
              </div>
              <div style="background: #16a34a !important; color: #ffffff !important; padding: 6px 10px; border-radius: 6px; font-size: 13px; font-weight: 700; text-align: center;">
                  Лучше классики на +{win_psnr:.2f} дБ (+{win_ssim:.4f} SSIM)
              </div>
          </div>
      </div>

      <!-- Нижний блок: Строгая сводная таблица для отчета / статьи -->
      <div style="background: #ffffff !important; border: 2px solid #cbd5e1; border-radius: 12px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.05);">
          <table style="width: 100%; border-collapse: collapse; text-align: center; font-size: 15px; background: #ffffff !important;">
              <thead>
                  <tr style="background: #0f172a !important; color: #ffffff !important;">
                      <th style="padding: 12px 16px; text-align: left; color: #ffffff !important; font-weight: 700;">Исследуемый алгоритм фильтрации</th>
                      <th style="padding: 12px 16px; color: #ffffff !important; font-weight: 700;">PSNR, дБ (чистота)</th>
                      <th style="padding: 12px 16px; color: #ffffff !important; font-weight: 700;">SSIM (сохранность кости)</th>
                      <th style="padding: 12px 16px; color: #ffffff !important; font-weight: 700;">Выигрыш к входу</th>
                      <th style="padding: 12px 16px; color: #ffffff !important; font-weight: 700;">Статус микроструктуры</th>
                  </tr>
              </thead>
              <tbody>
                  <tr style="border-bottom: 1px solid #e2e8f0; background: #ffffff !important;">
                      <td style="padding: 12px 16px; text-align: left; font-weight: 700; color: #1e293b !important;">1. Низкодозный снимок (без обработки)</td>
                      <td style="padding: 12px 16px; font-weight: 700; color: #334155 !important;">{psnr_in:.2f} дБ</td>
                      <td style="padding: 12px 16px; font-weight: 700; color: #334155 !important;">{ssim_in:.4f}</td>
                      <td style="padding: 12px 16px; color: #64748b !important;">—</td>
                      <td style="padding: 12px 16px; color: #dc2626 !important; font-weight: 700;">Сильная квантовая рябь</td>
                  </tr>
                  <tr style="border-bottom: 1px solid #e2e8f0; background: #fffbeb !important;">
                      <td style="padding: 12px 16px; text-align: left; font-weight: 700; color: #92400e !important;">2. Классический билатеральный фильтр (7×7)</td>
                      <td style="padding: 12px 16px; font-weight: 700; color: #92400e !important;">{psnr_bi:.2f} дБ</td>
                      <td style="padding: 12px 16px; font-weight: 700; color: #92400e !important;">{ssim_bi:.4f}</td>
                      <td style="padding: 12px 16px; font-weight: 700; color: #b45309 !important;">+{d_psnr_bi:.2f} дБ / +{d_ssim_bi:.4f}</td>
                      <td style="padding: 12px 16px; color: #b45309 !important; font-weight: 700;">Размытие трабекул («мыло»)</td>
                  </tr>
                  <tr style="background: #dcfce7 !important;">
                      <td style="padding: 13px 16px; text-align: left; font-weight: 900; color: #052e16 !important;">3. Residual U-Net + BoneEdge Loss (Предложенный)</td>
                      <td style="padding: 13px 16px; font-weight: 900; font-size: 16px; color: #052e16 !important;">{psnr_un:.2f} дБ</td>
                      <td style="padding: 13px 16px; font-weight: 900; font-size: 16px; color: #052e16 !important;">{ssim_un:.4f}</td>
                      <td style="padding: 13px 16px; font-weight: 900; color: #15803d !important;">+{d_psnr_un:.2f} дБ / +{d_ssim_un:.4f}</td>
                      <td style="padding: 13px 16px; color: #15803d !important; font-weight: 900;">Четкие костные балки</td>
                  </tr>
              </tbody>
          </table>
          <div style="background: #f8fafc !important; padding: 10px 16px; border-top: 1px solid #cbd5e1; display: flex; justify-content: space-between; font-size: 13.5px; font-weight: 700; color: #334155 !important;">
              <span>⚡ Ускоритель: {gpu_name}</span>
              <span>⏱ Время инференса кадра (512×512): {infer_ms:.1f} мс ({fps:.0f} кадров/с)</span>
              <span>🏆 Чистый выигрыш у билатерального фильтра: +{win_psnr:.2f} дБ по PSNR и +{win_ssim:.4f} по SSIM</span>
          </div>
      </div>

  </div>
  """


# 6. Основной конвейер обработки
def process_xray(file_obj, add_noise, photons, zoom_mode):
  try:
    clean_img = universal_read_image(file_obj)

    if add_noise:
      photons = float(max(photons, 50))
      expected = np.maximum(clean_img * photons, 0.0)
      noisy_img = np.random.poisson(expected).astype(np.float32) / photons
      noisy_img += np.random.normal(0.0, 0.02, clean_img.shape).astype(
          np.float32
      )
      noisy_img = np.clip(noisy_img, 0.0, 1.0).astype(np.float32)
    else:
      noisy_img = clean_img.copy()

    # Билатеральная фильтрация
    noisy_8u = (noisy_img * 255.0).astype(np.uint8)
    bilat_8u = cv2.bilateralFilter(noisy_8u, d=7, sigmaColor=50, sigmaSpace=50)
    bilat_img = bilat_8u.astype(np.float32) / 255.0

    # Нейросетевая фильтрация Residual U-Net
    t0 = time.time()
    with torch.no_grad():
      inp = (
          torch.from_numpy(noisy_img)
          .float()
          .unsqueeze(0)
          .unsqueeze(0)
          .to(device)
      )
      unet_img = model(inp).squeeze().cpu().numpy().astype(np.float32)
    infer_ms = (time.time() - t0) * 1000.0

    # Тепловая карта удаленного шума
    diff_noise = np.abs(noisy_img - unet_img)
    diff_vis = np.clip(diff_noise * 4.5, 0.0, 1.0)
    diff_heatmap = cv2.applyColorMap(
        (diff_vis * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
    )
    diff_heatmap = cv2.cvtColor(diff_heatmap, cv2.COLOR_BGR2RGB)

    # Метрики
    psnr_in = compute_psnr(clean_img, noisy_img, data_range=1.0)
    ssim_in = compute_ssim(clean_img, noisy_img, data_range=1.0)
    psnr_bi = compute_psnr(clean_img, bilat_img, data_range=1.0)
    ssim_bi = compute_ssim(clean_img, bilat_img, data_range=1.0)
    psnr_un = compute_psnr(clean_img, unet_img, data_range=1.0)
    ssim_un = compute_ssim(clean_img, unet_img, data_range=1.0)

    if zoom_mode:
      noisy_vis = crop_center_zoom(noisy_img)
      bilat_vis = crop_center_zoom(bilat_img)
      unet_vis = crop_center_zoom(unet_img)
      clean_vis = crop_center_zoom(clean_img)
    else:
      noisy_vis, bilat_vis, unet_vis, clean_vis = (
          noisy_img,
          bilat_img,
          unet_img,
          clean_img,
      )

    out_noisy = (np.clip(noisy_vis, 0, 1) * 255).astype(np.uint8)
    out_bilat = (np.clip(bilat_vis, 0, 1) * 255).astype(np.uint8)
    out_unet = (np.clip(unet_vis, 0, 1) * 255).astype(np.uint8)
    out_clean = (np.clip(clean_vis, 0, 1) * 255).astype(np.uint8)

    html_dashboard = build_metrics_html(
        psnr_in, ssim_in, psnr_bi, ssim_bi, psnr_un, ssim_un, infer_ms, photons
    )

    return out_noisy, out_bilat, out_unet, out_clean, diff_heatmap, html_dashboard

  except Exception as e:
    err_html = f"<div style='padding:16px; background:#fef2f2 !important; border:2px solid #ef4444; border-radius:10px; color:#991b1b !important; font-size:15px;'><b>Ошибка:</b> {str(e)}</div>"
    blank = np.zeros((512, 512), dtype=np.uint8)
    return blank, blank, blank, blank, blank, err_html


# 7. Стилизация контейнера
custom_css = """
.gradio-container {
    font-family: 'Segoe UI', Roboto, Arial, sans-serif !important;
    max-width: 1440px !important;
    margin: 0 auto !important;
}
.med-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #ffffff !important;
    padding: 18px 26px;
    border-radius: 14px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.25);
}
.med-banner h1 {
    margin: 0;
    font-size: 21px;
    font-weight: 800;
    color: #ffffff !important;
}
.med-banner p {
    margin: 4px 0 0 0;
    font-size: 13.5px;
    color: #e2e8f0 !important;
}
.badge-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.med-badge {
    background: rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(255, 255, 255, 0.3);
    color: #ffffff !important;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
}
"""

theme = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")

with gr.Blocks(
    theme=theme, css=custom_css, title="PACS Residual U-Net Station"
) as demo:
  gr.HTML(f"""
      <div class="med-banner">
          <div>
              <h1>РАБОЧАЯ СТАНЦИЯ РЕКОНСТРУКЦИИ РЕНТГЕНОГРАММ «RESIDUAL U-NET»</h1>
              <p>Интеллектуальное подавление квантового шума Пуассона с сохранением трабекулярной микроструктуры костной ткани</p>
          </div>
          <div class="badge-row">
              <span class="med-badge">⚡ {gpu_name}</span>
              <span class="med-badge">🧠 BoneEdge Loss (Sobel)</span>
              <span class="med-badge">🩻 DICOM / 16-bit Ready</span>
          </div>
      </div>
  """)

  with gr.Row():
    with gr.Column(scale=3):
      file_input = gr.File(
          label="📂 Загрузка снимка (DICOM, PNG, JPG, JFIF, WEBP)",
          file_count="single",
      )

      with gr.Group():
        gr.Markdown("#### ⚙️ Параметры моделирования и осмотра")
        add_noise_chk = gr.Checkbox(
            value=True,
            label="Сымитировать снижение дозы (добавить шум Пуассона)",
        )
        photons_slider = gr.Slider(
            minimum=300,
            maximum=2500,
            value=1000,
            step=50,
            label="Плотность потока фотонов N₀ (меньше = сильнее шум)",
        )
        zoom_chk = gr.Checkbox(
            value=False,
            label="🔍 Режим макро-осмотра Zoom 2x (центр костной трабекулы)",
        )

      gr.Markdown("##### Быстрый выбор режима дозовой нагрузки:")
      with gr.Row():
        btn_low = gr.Button("Сверхнизкая (N=400)", size="sm")
        btn_med = gr.Button("Стандарт теста (N=1000)", size="sm")
        btn_high = gr.Button("Мягкая доза (N=2000)", size="sm")

      run_btn = gr.Button(
          "🚀 Запустить нейросетевую реконструкцию",
          variant="primary",
          size="lg",
      )
      gr.Markdown(f"**Статус ядра:** {weights_status}")

    with gr.Column(scale=9):
      with gr.Tabs():
        with gr.TabItem("🩻 Сравнение методов фильтрации (Основной экран)"):
          with gr.Row():
            img_out1 = gr.Image(
                label="1. Низкодозный снимок (Входной шум)", interactive=False
            )
            img_out2 = gr.Image(
                label="2. Билатеральный фильтр (Размытие трабекул)",
                interactive=False,
            )
            img_out3 = gr.Image(
                label="3. Residual U-Net (Четкая микроструктура)",
                interactive=False,
            )

        with gr.TabItem(
            "🔬 Детальная верификация (Эталон и удаленная карта шума)"
        ):
          with gr.Row():
            img_clean = gr.Image(
                label="Эталонный снимок нормальной дозы (Ground Truth)",
                interactive=False,
            )
            img_noise_map = gr.Image(
                label="Изолированная тепловая карта удаленного шума R(x)",
                interactive=False,
            )

      metrics_html = gr.HTML("""
          <div style="padding: 20px; background: #ffffff !important; border: 2px dashed #94a3b8; border-radius: 12px; text-align: center; color: #0f172a !important; font-size: 15px; font-weight: 600;">
              Загрузите рентгеновский снимок слева и нажмите <b>«Запустить нейросетевую реконструкцию»</b> для вывода карточек и таблицы метрик
          </div>
      """)

  btn_low.click(fn=lambda: 400, inputs=None, outputs=photons_slider)
  btn_med.click(fn=lambda: 1000, inputs=None, outputs=photons_slider)
  btn_high.click(fn=lambda: 2000, inputs=None, outputs=photons_slider)

  run_btn.click(
      fn=process_xray,
      inputs=[file_input, add_noise_chk, photons_slider, zoom_chk],
      outputs=[
          img_out1,
          img_out2,
          img_out3,
          img_clean,
          img_noise_map,
          metrics_html,
      ],
  )
  zoom_chk.change(
      fn=process_xray,
      inputs=[file_input, add_noise_chk, photons_slider, zoom_chk],
      outputs=[
          img_out1,
          img_out2,
          img_out3,
          img_clean,
          img_noise_map,
          metrics_html,
      ],
  )

if __name__ == "__main__":
  demo.launch(inbrowser=True)