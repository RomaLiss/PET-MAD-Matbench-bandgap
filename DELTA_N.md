# Предсказание двулучепреломления Δn

Модель предсказывает величину Δn по кристаллической структуре. Значение безразмерно.
Энкодер PET-MAD-S 1.5.0 дообучен на PBE и HSE, затем обучены пулинг и голова
для Δn на NOEMD. Энкодер HSE обучался на смеси NOEMD, MEGNet и Kim.

На тестовой части NOEMD (1051 структура) MAE составляет 0,05563. Разбиение по
формулам, seed 42. Среди 138 материалов с Δn ≥ 0,2 MAE равна 0,22512; модель
склонна занижать большие значения. Результат получен для одного разбиения.

Установка и подготовка весов:

```bash
git clone https://github.com/RomaLiss/PET-MAD-Matbench-bandgap.git
cd PET-MAD-Matbench-bandgap
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Скачайте `noemd_dn_v2_mix_delta003.pth` из [релиза модели Δn](https://github.com/RomaLiss/PET-MAD-Matbench-bandgap/releases/tag/dn-v2-20261126) и поместите в папку `model/`. При первом запуске исходный PET-MAD скачивается автоматически. Для использования CUDA передайте `device="cuda"`.

```python
from ase.io import read
from bandgap.inference import BandgapPredictor

model = BandgapPredictor(checkpoint="model/noemd_dn_v2_mix_delta003.pth")
structure = read("structure.cif")
delta_n = model(structure)
print(f"Δn = {delta_n:.4f}")
```

Предсказание относится к выбранной ориентации структуры. Для работы весов требуется `upet==0.1.2`, эта версия указана в зависимостях проекта.
