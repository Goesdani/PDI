# PDI, Processamento Digital de Imagens

Atividades e experimentos da disciplina de Processamento Digital de Imagens, em Python, com OpenCV, NumPy e Matplotlib.

## O que tem aqui

- `aula1pdi/lab01.py`: detecção de bordas em uma foto (`foto.jpg`) com os detectores Sobel, Laplacian e Canny, com os três resultados lado a lado.
- `aula2pdi/lab02.py`: adição de ruído gaussiano artificial a uma foto (`foto.jpg`), para observar o efeito do ruído na imagem.
- `PDI/pratica03/lab3.py`: quantização de cores da imagem (`image.jpg`) com 8 níveis de cinza por canal e quantização com K-means, salvando as imagens resultantes (`img_quantizar.jpg` e `img_kmeans.png`).

## Tecnologias

Python, OpenCV (cv2), NumPy e Matplotlib.

## Como rodar

Cada script deve ser executado a partir da sua própria pasta, porque ele lê a imagem que está ao lado dele.

```bash
pip install opencv-python numpy matplotlib
```

```bash
cd aula1pdi
python lab01.py
```

```bash
cd aula2pdi
python lab02.py
```

```bash
cd PDI/pratica03
python lab3.py
```

## O que aprendi

Prática com leitura e exibição de imagens, detectores de bordas, efeito de ruído e quantização de cores com K-means.

> A confirmar pelo Daniel: o nome oficial da disciplina e o período em que as atividades foram feitas, para completar a descrição acima.
