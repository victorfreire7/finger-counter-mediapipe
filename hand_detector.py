import os
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# (tip, pip) de cada dedo, exceto polegar - índices dos 21 landmarks do MediaPipe Hands
FINGER_TIPS_PIPS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # indicador, médio, anelar, mínimo
THUMB_TIP, THUMB_IP, PINKY_MCP = 4, 3, 17


def ensure_model():
    """Baixa o modelo hand_landmarker.task se ele ainda não existir localmente."""
    if not os.path.exists(MODEL_PATH):
        print("Baixando modelo hand_landmarker.task (uma vez só)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Modelo baixado.")


def create_detector():
    ensure_model()
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def count_fingers(hand_landmarks):
    """Recebe os 21 landmarks de uma mão e retorna quantos dedos estão esticados."""
    count = 0

    for tip_idx, pip_idx in FINGER_TIPS_PIPS:
        if hand_landmarks[tip_idx].y < hand_landmarks[pip_idx].y:
            count += 1

    def dist(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    # Polegar: comparação por distância até a base do mindinho, funciona
    # independente de ser mão esquerda ou direita
    pinky_mcp = hand_landmarks[PINKY_MCP]
    if dist(hand_landmarks[THUMB_TIP], pinky_mcp) > dist(hand_landmarks[THUMB_IP], pinky_mcp):
        count += 1

    return count
