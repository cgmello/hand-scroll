# hand-scroll

Vire páginas e role PDFs no Mac **sem tocar em nada**: a webcam acompanha a sua mão e o script envia rolagem ou teclas de página para o app que estiver em primeiro plano (Preview, Books, Acrobat, navegador...).

Feito para ler livros em PDF na tela com as mãos livres.

<p align="center">
  <img src="https://developers.google.com/static/edge/mediapipe/images/solutions/loops/hand_landmarker_processed.webp" alt="MediaPipe Hand Landmarker rastreando uma mão em vídeo" width="480">
  <br>
  <sub>MediaPipe Hand Landmarker em ação. Imagem: <a href="https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker">Google for Developers</a>, licença <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</sub>
</p>

## Como funciona

```
Webcam ──► OpenCV ──► MediaPipe Hand Landmarker ──► classify() ──► Quartz (macOS)
           (quadros)   (21 pontos da mão)           (gesto)        (scroll / teclas)
```

1. **OpenCV** (`opencv-python`) captura os quadros da webcam e desenha a janela de preview.
2. **MediaPipe Hand Landmarker** recebe cada quadro e devolve **21 landmarks** da mão (pulso, articulações e pontas dos dedos, com x/y/z normalizados). Por dentro são dois modelos leves (detector de palma e localizador de pontos) empacotados em `hand_landmarker.task`, que rodam na CPU via LiteRT/XNNPACK. O modelo (~8 MB) é baixado automaticamente na primeira execução.
   ![Os 21 landmarks da mão no MediaPipe](docs/hand_landmarks.png)

   A numeração segue a do MediaPipe. Veja também o [guia oficial do Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).

3. **`classify()`** transforma os pontos em gestos com regras geométricas simples:
   - um dedo está esticado quando a ponta fica mais longe do pulso do que a articulação do meio;
   - a pinça é a ponta do polegar (ponto 4) encostada na ponta do indicador (ponto 8).
4. **Quartz** (`pyobjc-framework-Quartz`) injeta eventos nativos de rolagem (`CGEventCreateScrollWheelEvent`) e de teclado (`CGEventCreateKeyboardEvent`) no macOS.

## Gestos

| Gesto | Nome (`--only-gesture`) | Ação |
|---|---|---|
| 🤏 Pinça (polegar + indicador) e mover a mão para cima/baixo | `pinch` | Rolagem contínua, como arrastar o papel |
| ☝️ Só o indicador levantado | `one` | Próxima página (segurar > 1,5 s folheia) |
| ✌️ Indicador + médio levantados | `two` | Página anterior (segurar > 1,5 s folheia) |
| ✊ Punho fechado por 1 s | `fist` | Pausa / retoma |
| ✋ Mão aberta | — | Neutro, não faz nada |

Na prática, a **pinça** é o gesto mais confiável. Para usar só ela:

```bash
python hand_scroll.py --only-gesture pinch
```

## Requisitos

- macOS (os eventos de teclado e rolagem usam Quartz)
- Python 3.10–3.12 (se o `pip` não encontrar o `mediapipe`, use `brew install python@3.12`)
- Webcam (a embutida, uma externa ou o iPhone via Câmera de Continuidade)

## Instalação

```bash
git clone git@github.com:cgmello/hand-scroll.git
cd hand-scroll
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Permissões

Em **Ajustes do Sistema → Privacidade e Segurança**, ative o app de onde você roda o script (Terminal, iTerm, VS Code...) em:

- **Câmera**: sem ela, o OpenCV não abre a webcam.
- **Acessibilidade**: sem ela, o macOS **ignora em silêncio** a rolagem e as teclas.

Feche e reabra o Terminal depois de dar as permissões. Se o app não aparecer na lista de Câmera, force o pedido de novo:

```bash
tccutil reset Camera com.apple.Terminal      # iTerm: com.googlecode.iterm2
```

Dica: se você usa as Reações de vídeo do macOS, o gesto ✌️ pode soltar balões na imagem. Desligue as Reações no ícone verde da câmera na barra de menus.

## Uso

```bash
python hand_scroll.py [opções]
```

Depois de iniciar, **clique no PDF** para que o leitor fique em primeiro plano. Para sair, aperte `q` na janela de preview ou `Ctrl+C` no Terminal.

| Opção | Padrão | Descrição |
|---|---|---|
| `--only-gesture LISTA` | todos | Ativa só alguns gestos: `pinch`, `one`, `two`, `fist` ou `pages` (= `one,two`). Ex.: `--only-gesture pinch,fist` |
| `--scroll-gain N` | `2500` | Sensibilidade da pinça (maior rola mais por movimento) |
| `--invert-scroll` | — | Inverte o sentido da rolagem da pinça |
| `--keys page\|arrows\|updown` | `page` | Teclas de ☝️/✌️: Page Down/Up, setas →/← ou setas ↓/↑ |
| `--camera N` | `0` | Índice da câmera (tente `1` se houver mais de uma) |
| `--no-preview` | — | Não abre a janela com a imagem da câmera |

Ajustes finos (tempo de segurar um gesto, repetição, zona morta da pinça) ficam nas constantes no topo de `hand_scroll.py`.

## Possíveis extensões com outros modelos do MediaPipe

O MediaPipe tem outros modelos no mesmo formato (`.task`, API `mediapipe.tasks.python.vision`). Eles poderiam rodar em paralelo ao Hand Landmarker e oferecer controle **sem as mãos**:

### Face Landmarker
- **478 pontos 3D do rosto**: contorno dos olhos, íris, sobrancelhas, lábios e queixo.
- **52 blendshapes**: notas de 0 a 1 para expressões, como `eyeBlinkLeft`/`eyeBlinkRight`, `jawOpen`, `mouthSmileLeft`/`Right`, `browInnerUp` e `mouthPucker`. Permitem gatilhos diretos, por exemplo `jawOpen > 0.5`, sem precisar calcular geometria.
- **Matriz de transformação da cabeça**: dá a inclinação e a rotação da cabeça.
- Ideias: virar a página com um aceno de cabeça para baixo, abrindo a boca ou levantando as sobrancelhas. Piscar é arriscado, porque piscamos sem querer o tempo todo; daria para exigir uma piscada longa ou de um olho só.

### Pose Landmarker
- **33 pontos do corpo inteiro**: ombros, cotovelos, punhos, quadril, joelhos, além de nariz, olhos e orelhas de forma mais grosseira.
- Ideias: gestos de braço maiores, como levantar o braço para avançar, úteis quando você lê longe da tela.

### Face Detector
- Só localiza o rosto (caixa + 6 pontos básicos). É bem leve.
- Ideias: pausar automaticamente quando você sai da frente da câmera e retomar quando volta.

### Gesture Recognizer
- Classificador pronto de 7 gestos de mão (`Open_Palm`, `Closed_Fist`, `Pointing_Up`, `Victory`, `Thumb_Up`, `Thumb_Down`, `ILoveYou`). Não tem pinça, por isso este projeto classifica os gestos à mão a partir dos landmarks. Ainda assim, pode substituir `classify()` para os gestos estáticos.

Documentação: <https://ai.google.dev/edge/mediapipe/solutions/guide>

## Estrutura

```
hand_scroll.py      # script completo
requirements.txt    # mediapipe, opencv-python, pyobjc-framework-Quartz
.gitignore          # ignora o modelo baixado e o venv
docs/hand_landmarks.png  # diagrama dos 21 pontos da mão
```

## Limitações

- Só funciona no macOS. Para Windows ou Linux, seria preciso trocar a parte do Quartz por algo como `pynput`.
- As teclas e a rolagem vão para o app em foco. Se você clicar em outra janela, é ela que vai rolar.
- Os limites dos gestos foram calibrados por estimativa. Iluminação fraca ou a mão muito longe da câmera atrapalham a detecção.
