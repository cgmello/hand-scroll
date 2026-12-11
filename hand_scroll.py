#!/usr/bin/env python3
"""
hand_scroll.py — vire páginas de um PDF no Mac com gestos da mão (webcam).

Gestos (mostre a mão para a câmera, palma voltada para ela):
  ☝️  só o indicador levantado ............ próxima página
  ✌️  indicador + médio levantados ........ página anterior
       (segurar o gesto > 1,5 s repete a cada 0,7 s, para folhear rápido)
  🤏  pinça (polegar + indicador juntos) e mova a mão para cima/baixo
       ...................................... rolagem contínua ("arrastar o papel")
  ✊  punho fechado por 1 s ................ pausa / retoma
  ✋  mão aberta ............................ neutro (não faz nada)

As teclas vão para o app em primeiro plano: deixe o leitor de PDF focado.

Instalação (Python 3.10–3.12 recomendado):
  python3 -m venv ~/hand-scroll-venv
  source ~/hand-scroll-venv/bin/activate
  pip install mediapipe opencv-python pyobjc-framework-Quartz
  python hand_scroll.py            # q na janela de preview, ou Ctrl+C, para sair

Opções:
  --keys page|arrows|updown   teclas usadas (padrão: page = Page Down / Page Up)
  --camera N                  índice da câmera (padrão 0)
  --no-preview                não abre a janela com a imagem da câmera
  --scroll-gain N             sensibilidade da rolagem por pinça (padrão 2500)
  --invert-scroll             inverte o sentido da rolagem por pinça
  --only-gesture LISTA        ativa só alguns gestos (pinch, one, two, fist, pages)
                              ex.: --only-gesture pinch

Permissões (Ajustes do Sistema → Privacidade e Segurança):
  Câmera e Acessibilidade para o app de onde você roda o script (Terminal,
  iTerm, VS Code...). Sem Acessibilidade, as teclas são ignoradas em silêncio.
"""
import argparse
import math
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    import Quartz
except ImportError:
    sys.exit("Falta o pyobjc: pip install pyobjc-framework-Quartz (só funciona no macOS)")

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

KEYCODES = {"pagedown": 121, "pageup": 116, "right": 124, "left": 123,
            "down": 125, "up": 126}
KEYMAPS = {"page": ("pagedown", "pageup"),
           "arrows": ("right", "left"),
           "updown": ("down", "up")}

POSE_HOLD = 0.25      # s que um gesto precisa ficar estável antes de disparar
REPEAT_AFTER = 1.5    # s segurando o gesto para começar a repetir
REPEAT_EVERY = 0.7    # s entre repetições
FIST_HOLD = 1.0       # s de punho fechado para pausar/retomar
PINCH_DEADZONE = 0.003  # movimento mínimo (fração da altura do quadro) para rolar

# ASCII puro: o putText do OpenCV não desenha acentos nem emoji
POSE_LABELS = {None: "sem mao", "open": "mao aberta (neutro)", "fist": "punho",
               "one": "1 dedo -> proxima", "two": "2 dedos -> anterior",
               "pinch": "pinca -> rolar", "other": "-"}


# ---------- saída para o macOS ----------

def press(key):
    code = KEYCODES[key]
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(None, code, down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def scroll(pixels):
    ev = Quartz.CGEventCreateScrollWheelEvent(
        None, Quartz.kCGScrollEventUnitPixel, 1, int(round(pixels)))
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


# ---------- reconhecimento de gestos ----------

def _d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def classify(lm):
    """Classifica a pose da mão a partir dos 21 landmarks do MediaPipe."""
    wrist = lm[0]
    size = _d(lm[0], lm[9]) or 1e-6  # pulso → base do dedo médio

    def extended(tip, pip):
        return _d(lm[tip], wrist) > _d(lm[pip], wrist) * 1.15

    idx, mid = extended(8, 6), extended(12, 10)
    ring, pinky = extended(16, 14), extended(20, 18)

    # pinça: polegar encostado no indicador, com o indicador afastado da palma
    if _d(lm[4], lm[8]) < 0.28 * size and _d(lm[8], wrist) > 1.0 * size:
        return "pinch"
    if idx and mid and ring and pinky:
        return "open"
    if not (idx or mid or ring or pinky):
        return "fist"
    if idx and not mid and not ring and not pinky:
        return "one"
    if idx and mid and not ring and not pinky:
        return "two"
    return "other"


# ---------- main ----------

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Baixando o modelo de mão do MediaPipe (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def main():
    ap = argparse.ArgumentParser(description="Vire páginas de PDF com gestos da mão.")
    ap.add_argument("--keys", choices=KEYMAPS.keys(), default="page")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--scroll-gain", type=float, default=2500.0)
    ap.add_argument("--invert-scroll", action="store_true")
    ap.add_argument("--only-gesture", metavar="LISTA", default=None,
                    help="ativa só estes gestos, separados por vírgula: "
                         "pinch, one, two, fist, ou 'pages' (= one,two). "
                         "Ex.: --only-gesture pinch   |   --only-gesture pinch,fist")
    args = ap.parse_args()

    all_gestures = {"pinch", "one", "two", "fist"}
    if args.only_gesture:
        allowed = set()
        for g in args.only_gesture.lower().replace(" ", "").split(","):
            if g == "pages":
                allowed |= {"one", "two"}
            elif g in all_gestures:
                allowed.add(g)
            elif g:
                ap.error(f"gesto desconhecido: {g!r} (use pinch, one, two, fist ou pages)")
        if not allowed:
            ap.error("--only-gesture precisa de pelo menos um gesto")
    else:
        allowed = all_gestures

    ensure_model()
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    ))

    # Na 1ª execução o macOS mostra o pedido de permissão de câmera de forma
    # assíncrona e o OpenCV falha na hora; tentamos de novo por até ~30 s.
    cap = None
    for attempt in range(15):
        cap = cv2.VideoCapture(args.camera)
        if cap.isOpened():
            break
        cap.release()
        if attempt == 0:
            print("Aguardando permissão de câmera... (clique em Permitir se o macOS perguntar)")
        time.sleep(2)
    if not cap or not cap.isOpened():
        sys.exit("Não consegui abrir a câmera.\n"
                 "1) Ajustes do Sistema → Privacidade e Segurança → Câmera: ative o app de "
                 "onde você roda o script (Terminal, iTerm, VS Code...).\n"
                 "2) Se ele não aparece na lista: tccutil reset Camera com.apple.Terminal "
                 "e rode de novo para o pedido aparecer.\n"
                 "3) Feche e reabra o Terminal depois de dar a permissão.\n"
                 "4) Com mais de uma câmera, tente --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    next_key, prev_key = KEYMAPS[args.keys]
    sign = -1.0 if args.invert_scroll else 1.0

    paused = False
    pose, pose_since, fired, last_fire = None, time.monotonic(), False, 0.0
    pinch_y = None
    t0, last_ts = time.monotonic(), -1

    names = {"one": "☝️ próxima", "two": "✌️ anterior",
             "pinch": "🤏 rolar", "fist": "✊ 1s pausa"}
    active = " | ".join(names[g] for g in ("one", "two", "pinch", "fist") if g in allowed)
    print(f"Pronto. Deixe o leitor de PDF em primeiro plano. {active} | Ctrl+C sai")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)  # espelha: esquerda/direita como no espelho
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            now = time.monotonic()
            ts = max(int((now - t0) * 1000), last_ts + 1)
            last_ts = ts
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            lm = res.hand_landmarks[0] if res.hand_landmarks else None
            new_pose = classify(lm) if lm else None
            if new_pose in all_gestures and new_pose not in allowed:
                new_pose = "other"  # gesto desativado: tratado como neutro

            if new_pose != pose:
                pose, pose_since, fired, pinch_y = new_pose, now, False, None
            held = now - pose_since

            if pose == "fist" and held >= FIST_HOLD and not fired:
                paused, fired = not paused, True
                print("⏸  pausado" if paused else "▶️  ativo")

            elif not paused and pose in ("one", "two"):
                key = next_key if pose == "one" else prev_key
                if not fired and held >= POSE_HOLD:
                    press(key)
                    fired, last_fire = True, now
                    print("→ próxima" if pose == "one" else "← anterior")
                elif fired and held >= REPEAT_AFTER and now - last_fire >= REPEAT_EVERY:
                    press(key)
                    last_fire = now

            elif not paused and pose == "pinch" and held >= 0.1:
                y = (lm[4].y + lm[8].y) / 2
                if pinch_y is None:
                    pinch_y = y
                else:
                    smooth = 0.5 * pinch_y + 0.5 * y
                    dy = smooth - pinch_y
                    if abs(dy) >= PINCH_DEADZONE:
                        # mão sobe → página sobe (como arrastar o papel)
                        scroll(sign * dy * args.scroll_gain)
                        pinch_y = smooth

            if not args.no_preview:
                h, w = frame.shape[:2]
                if lm:
                    for p in lm:
                        cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (0, 255, 0), -1)
                label = "PAUSADO (punho 1s p/ voltar)" if paused else POSE_LABELS.get(pose, "")
                color = (0, 0, 255) if paused else (255, 255, 255)
                cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 0), -1)
                cv2.putText(frame, label, (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.imshow("Hand Scroll (q para sair)", cv2.resize(frame, (w // 2, h // 2)))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
