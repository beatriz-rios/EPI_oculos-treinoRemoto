"""
Script de Treinamento YOLO com GPU AMD (DirectML)
==================================================
A FirePro W7000 é uma GPU AMD, então não suporta CUDA (NVIDIA).
Este script tenta usar DirectML para treinar na GPU AMD.

USO:
    python treinar_modelo.py
"""

import torch
import torch_directml

# ==============================================================================
# 1. VERIFICAÇÃO DA GPU AMD
# ==============================================================================
print("=" * 60)
print("VERIFICAÇÃO DE HARDWARE")
print("=" * 60)

try:
    dml_device = torch_directml.device()
    print(f"[OK] GPU AMD detectada via DirectML: {dml_device}")
    DEVICE = dml_device
except Exception as e:
    print(f"[AVISO] DirectML não disponível: {e}")
    print("[AVISO] Treinamento será feito na CPU (mais lento)")
    DEVICE = "cpu"

# ==============================================================================
# 2. CONFIGURAÇÕES DO TREINAMENTO
# ==============================================================================

# Ajuste estes valores conforme necessário:
MODELO_BASE = "yolov8n.pt"          # Modelo base (nano = mais leve)
ARQUIVO_DATA = "data.yaml"          # Seu arquivo de dados
EPOCHS = 600                        # Quantidade de épocas
IMGSZ = 640                         # Tamanho da imagem
BATCH_SIZE = 4                      # Reduzido para a FirePro W7000 (4GB VRAM)

# ==============================================================================
# 3. TREINAMENTO
# ==============================================================================
from ultralytics import YOLO

print("\n" + "=" * 60)
print("INICIANDO TREINAMENTO")
print(f"  Modelo base: {MODELO_BASE}")
print(f"  Dados:       {ARQUIVO_DATA}")
print(f"  Épocas:      {EPOCHS}")
print(f"  Tamanho img: {IMGSZ}")
print(f"  Batch size:  {BATCH_SIZE}")
print(f"  Dispositivo: {DEVICE}")
print("=" * 60)

model = YOLO(MODELO_BASE)

# Tenta treinar com DirectML
try:
    model.to(DEVICE)
    results = model.train(
        data=ARQUIVO_DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        device=DEVICE,
        verbose=True,
    )
    print("\n[SUCESSO] Treinamento concluído com GPU AMD!")

except Exception as e:
    print(f"\n[AVISO] Erro ao treinar com DirectML: {e}")
    print("[AVISO] Tentando novamente com CPU...")

    # Fallback: treinar com CPU
    model_cpu = YOLO(MODELO_BASE)
    results = model_cpu.train(
        data=ARQUIVO_DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        device="cpu",
        verbose=True,
    )
    print("\n[SUCESSO] Treinamento concluído com CPU!")

print("\n" + "=" * 60)
print("TREINAMENTO FINALIZADO")
print("O modelo treinado está em: runs/detect/train/weights/best.pt")
print("=" * 60)
