👨‍💻 Integrante responsável
Mateus Teni Pierro — RM: 555125



# 🧠 Checkpoint 02 — Redes Neurais com Keras + Visão Computacional  
**Disciplina:** Disruptive Architectures: IoT, IOB e Generative AI  

---

## 🎯 Objetivo Geral
Este projeto tem como objetivo aplicar conceitos de **Redes Neurais Artificiais (Keras/TensorFlow)** e **Visão Computacional** para resolver problemas de classificação e regressão, além de comparar diferentes abordagens de detecção de imagens/vídeos utilizando ferramentas modernas.

---

## 🧩 Estrutura do Repositório
checkpoint02-redes-visao/
├─ P01_Redes_Neurais/
│ ├─ scripts/
│ │ ├─ train_wine_classification.py
│ │ ├─ train_housing_regression.py
│ ├─ requirements.txt
│ ├─ results/
│ └─ README_P01.md
│
├─ P02_Visao_Computacional/
│ ├─ mediapipe_demo/
│ │ ├─ mediapipe_hand_demo.py
│ ├─ yolov8_colab/
│ ├─ datasets_links.md
│ └─ README_P02.md
│
├─ README.md
└─ .gitignore

yaml
Copiar código

---

## 🧮 Parte 01 — Redes Neurais (40%)
### 📘 Descrição
Nesta etapa foram desenvolvidos **dois modelos com Keras** (TensorFlow):
1. **Classificação** com o dataset **Wine (UCI)**  
2. **Regressão** com o dataset **California Housing**

Os scripts estão em `P01_Redes_Neurais/scripts/` e utilizam o Keras para comparar o desempenho de redes neurais com modelos tradicionais do scikit-learn.

### ⚙️ Execução
```bash
# Criar ambiente virtual
python -m venv venv
venv\Scripts\activate  # ou source venv/bin/activate no Linux/Mac

# Instalar dependências
pip install -r P01_Redes_Neurais/requirements.txt

# Executar classificação
python P01_Redes_Neurais/scripts/train_wine_classification.py

# Executar regressão
python P01_Redes_Neurais/scripts/train_housing_regression.py
🔢 Hiperparâmetros principais
Modelo	Camadas	Neurônios	Função de Ativação	Loss	Épocas	Batch
Wine (classificação)	2	32	ReLU / Softmax	Categorical Crossentropy	100	16
Housing (regressão)	3	64-32-16	ReLU / Linear	MSE	200	32

📊 Resultados (exemplo esperado)
Modelo	Métrica	Valor
Keras (Wine)	Acurácia	~0.95
RandomForest (Wine)	Acurácia	~0.98
Keras (Housing)	RMSE	~0.45
RandomForest (Housing)	RMSE	~0.40

As métricas exatas são salvas automaticamente nos arquivos .txt dentro da pasta results/.

👁️ Parte 02 — Visão Computacional (60%)
Nesta parte o grupo aplicou duas ferramentas diferentes para resolver tarefas de detecção, rastreamento ou classificação de imagens/vídeos.

🧰 Ferramentas escolhidas
YOLOv8 (Ultralytics) — Treinamento no Google Colab usando dataset público do Roboflow ou Kaggle.

MediaPipe (Google) — Detecção em tempo real de mãos e gestos usando webcam local.

⚙️ YOLOv8 (Ultralytics)
Etapas no Colab:

python
Copiar código
!pip install ultralytics
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(data='data.yaml', epochs=50, imgsz=640, batch=16, lr0=0.01)
Dataset:
Utilizar dataset do Roboflow ou Kaggle com link público.
O dataset deve conter imagens rotuladas em formato YOLOv8 (train/valid).
👉 Coloque o link público em P02_Visao_Computacional/datasets_links.md

🖐️ MediaPipe (Reconhecimento de Mãos)
O script P02_Visao_Computacional/mediapipe_demo/mediapipe_hand_demo.py usa a webcam para detectar e rastrear as mãos em tempo real com mediapipe.

Para executar:

bash
Copiar código
pip install mediapipe opencv-python
python P02_Visao_Computacional/mediapipe_demo/mediapipe_hand_demo.py


📚 Comparativo entre as abordagens
Critério	YOLOv8	MediaPipe
Tipo	Modelo treinado supervisionado	Modelo pré-treinado (pose/gestos)
Dataset necessário	Sim	Não
Execução	Colab / GPU	Local / CPU
Tarefa	Detecção de objetos	Rastreamento de mãos e gestos
Métricas	mAP, precision, recall	FPS, confiabilidade visual
Pontos fortes	Alta precisão, versátil	Simplicidade e tempo real
Limitações	Exige dataset e treino	Limitado a padrões conhecidos

🔗 Datasets usados
Wine Dataset (UCI): https://archive.ics.uci.edu/dataset/109/wine

California Housing: integrado no scikit-learn

Visão Computacional: Roboflow / Kaggle (link no arquivo datasets_links.md)

⚙️ Tecnologias e Bibliotecas
Python 3.10+

TensorFlow / Keras

scikit-learn

NumPy / Pandas

Matplotlib / Seaborn

OpenCV

MediaPipe

Ultralytics YOLOv8

📦 Resultados esperados
Modelos de Keras salvos em results/

Relatórios de métricas em .txt

Scripts funcionando localmente e notebooks de visão no Colab.
