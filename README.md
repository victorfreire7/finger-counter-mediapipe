# Contador de Dedos com MediaPipe

## Sobre o projeto

Este projeto foi desenvolvido com fins de estudo, com foco em visão computacional e processamento de imagem em tempo real com Python.

A aplicação acessa a webcam do computador, detecta a(s) mão(s) do usuário e conta quantos dedos estão esticados, exibindo o resultado sobre o próprio vídeo. Ele serve como o primeiro passo de um projeto maior: um sistema de óculos com câmera embutida que envia imagens capturadas para uma IA processar em tempo real.

A primeira versão detectava a mão por segmentação de cor de pele (OpenCV puro, com contornos e convex hull), mas a abordagem se mostrou instável com variações de iluminação e fundo. O projeto foi então migrado para o MediaPipe Hands, que detecta os 21 pontos (landmarks) da mão via modelo de ML, tornando a contagem de dedos puramente geométrica e muito mais robusta.

### Tecnologias utilizadas

- **Python** — linguagem principal do projeto
- **OpenCV** — captura da webcam, desenho dos landmarks na tela e exibição do vídeo
- **MediaPipe (Google) — Hand Landmarker Task API** — detecção dos 21 pontos da mão em tempo real, base para a contagem de dedos
- **NumPy** — suporte a operações numéricas

O objetivo principal é validar, de forma isolada e simples, o pipeline de captura + detecção que depois vai evoluir para um cenário com câmera embarcada e comunicação via Wi-Fi.

---

## File Tree

```
camera-teste/
├─ hand_detector.py
├─ main.py
├─ requirements.txt
└─ .gitignore
```

---

## Modo de Iniciação

1. Realizar o clone desse repositório:

```
git clone https://github.com/victorfreire7/finger-counter-mediapipe.git

cd finger-counter-mediapipe
```

2. Instalar as dependências:

```
pip install -r requirements.txt
```

3. Executar o projeto:

```
python main.py
```

Na primeira execução, o modelo `hand_landmarker.task` (~7MB) é baixado automaticamente pelo script e salvo localmente — é necessário estar conectado à internet nesse momento.

4. Mostre a mão para a câmera. A contagem de dedos aparece na tela, por mão detectada (até 2 mãos simultâneas). Pressione `q` para sair.

---

## Dependências

```
opencv-python
numpy
mediapipe
```
