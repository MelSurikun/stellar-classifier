# stellar-classifier
Can a model tell a quasar from a galaxy using only its light? We classify 100,000 objects from SDSS DR17 as stars, galaxies or quasars. A neural network (MLP) is compared with tree-based ensembles. Both use identical splits and metrics. We measure how much each model depends on redshift. Final project by the BotelloAI team in Machine Learning &amp; AI.

## Estructura
```
stellar-classifier/
├── data/star_classification.csv     datos crudos (SDSS17, Kaggle)
├── splits/                          partición única 70/15/15 (semilla 42)  ← Integrante 2
│   ├── idx_train.npy · idx_val.npy · idx_test.npy   (índices del CSV original)
│   └── resumen.json                 conteo por clase de cada parte
├── src/
│   ├── preprocess.py                pipeline: preparar_datos()            ← Integrante 2
│   └── metrics.py                   evaluar(), matriz de confusión, paleta ← Integrante 2
├── notebooks/
│   ├── 01_eda.ipynb (1)    02_preprocesamiento.ipynb (2)
│   ├── 03_rna.ipynb (3)    04_ensamble.ipynb (4)
│   └── 05_cierre.ipynb (5)
├── figs/                            figuras para el informe y las slides
├── resultados/                      metricas.csv y metricas_por_clase.csv (las llena evaluar())
├── proyecto_final.ipynb             notebook integrado                     ← Integrante 5
└── requirements.txt
```

## Cómo usar los datos y las métricas
```python
# Colab: !git clone https://github.com/MelSurikun/stellar-classifier.git
import sys; sys.path.insert(0, "/content/stellar-classifier/src")   # local: ruta a src/
from preprocess import preparar_datos
from metrics import evaluar, COLORES_CLASE, ORDEN_CLASES

d = preparar_datos(con_redshift=True, escalar=True)   # árboles: escalar=False · sin redshift: con_redshift=False
modelo.fit(d["X_train"], d["y_train"])                # class_weight: d["pesos"]
evaluar(d["y_val"], modelo.predict(d["X_val"]), modelo="MLP", variante="con_z", particion="val")
```
- Clases: `GALAXY=0, QSO=1, STAR=2`. Nadie vuelve a partir los datos; el test se usa una sola vez, al final.
- Gráficas: `palette=COLORES_CLASE`, `order=ORDEN_CLASES` (mismo color por clase en todo el proyecto).

- SUBIR CAMBIOS EN RAMA " MAIN "
- Melanie sube el README.md final
