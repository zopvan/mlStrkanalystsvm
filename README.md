# mlStrkanalystsvm

Proyek analisis risiko stroke menggunakan algoritma **Support Vector Machine (SVM)**.

## Deskripsi

Model ini digunakan untuk memprediksi risiko stroke pada pasien berdasarkan data klinis seperti usia, tekanan darah, kadar glukosa, BMI, dan faktor gaya hidup lainnya.

## Struktur Proyek

```
mlStrkanalystsvm/
├── preprocessing.py   # Modul preprocessing data
├── model.py           # Modul model SVM
├── train.py           # Script pelatihan model
├── requirements.txt   # Dependensi Python
└── README.md
```

## Instalasi

```bash
pip install -r requirements.txt
```

## Cara Penggunaan

Latih model dengan dataset stroke (format CSV):

```bash
python train.py --data path/to/stroke_data.csv --output svm_stroke_model.pkl
```

Parameter opsional:
- `--kernel` : jenis kernel SVM (`rbf`, `linear`, `poly`) — default: `rbf`
- `--C`      : parameter regularisasi — default: `1.0`
- `--gamma`  : koefisien kernel — default: `scale`

## Dataset

Dataset yang direkomendasikan: [Stroke Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

Kolom target: `stroke` (0 = tidak stroke, 1 = stroke)

## Teknologi

- Python 3.8+
- scikit-learn (SVM, preprocessing, evaluasi)
- pandas & numpy (manipulasi data)
- joblib (simpan/muat model)
