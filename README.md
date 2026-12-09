# Eigenfaces · تمييز وجوه من الصفر

<div dir="rtl">

**خط أنابيب Eigenfaces كامل: PCA بحساب القيم الذاتية لمصفوفة Gram، ومصنّف أقرب جار في فضاء الوجوه، وتقييم على LFW.**

![Eigenfaces · تمييز وجوه من الصفر](results/eigenfaces.png)

- دقة **76.4%** على 25% محجوزة من 1,288 صورة لسبعة أشخاص، مقابل **49.4%** من غير تبييض — التبييض لوحده بيدّي +27 نقطة.
- 100 مكوّن بيحفظوا **90.8%** من التباين.
- مفيش `sklearn.decomposition` في أي خطوة، والتحليل والتصنيف مكتوبين بالإيد.

## جرّبه في 30 ثانية

```bash
git clone https://github.com/shenoudaemad/eigenfaces-recognition
cd eigenfaces-recognition
./run_app.sh
```

على ويندوز: `run_app.bat`. الأمر بيعمل بيئة بايثون، ويسطّب المطلوب، ويشغّل التطبيق، وتفتح الرابط اللي بيطبعه. من غير أي مفتاح ولا حساب.

## الحدود

سبعة أشخاص بس، وصور مضبوطة الوجه. مش هينفع على وجوه حقيقية بإضاءة متغيّرة من غير كشف وتقويم للوجه الأول.

الصور الباقية (results/eigenfaces.png` و `results/reconstruction.png` و `results/explained_variance.png) والنتايج الكاملة في `results/`.

</div>

---

# Eigenfaces Face Recognition (PCA from scratch) (English)

The classic eigenfaces pipeline implemented from scratch: PCA via
eigendecomposition of the Gram matrix (no `sklearn.decomposition`), a whitened
1-nearest-neighbor classifier in face space, and reconstruction analysis.
Evaluated on Labeled Faces in the Wild (1,288 faces of 7 people, 62x47 px).

## Results

| Setting | Value |
|---|---|
| Test accuracy (25% held out, stratified) | **76.4%** |
| Classifier | 1-NN in whitened PCA space (100 components) |
| Variance kept by 100 components | 90.8% |
| Plain (unwhitened) 1-NN accuracy | 49.4% — whitening is worth +27 points |

![top eigenfaces](results/eigenfaces.png)
![reconstruction](results/reconstruction.png)
![explained variance](results/explained_variance.png)

Full numbers, including per-person accuracy, in [results/metrics.json](results/metrics.json).

## Run the app (ready to use)

Browse test faces, see predictions and eigenface reconstructions, or upload your own face photo. The LFW dataset downloads automatically on first launch (about 200 MB, cached).

```bash
git clone https://github.com/shenoudaemad/eigenfaces-recognition
cd eigenfaces-recognition
./run_app.sh          # Windows: double-click run_app.bat
```

That creates a virtualenv, installs the requirements and starts the app. Open the printed
address (usually http://127.0.0.1:7860) in your browser. Or do it by hand:

```bash
pip install -r requirements.txt
python app.py
```

Needs Python 3.9+. The app is a [Gradio](https://gradio.app) UI in [`app.py`](app.py).

## Usage

```bash
pip install -r requirements.txt
python demo.py   # downloads LFW via scikit-learn, trains, writes results/
```

## Layout

- `src/pca.py` — PCA from scratch (Gram-trick eigendecomposition for N << D)
- `demo.py` — LFW evaluation, eigenface gallery, reconstruction grid, variance curve

## License

MIT — see [LICENSE](LICENSE).
