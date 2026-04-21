## KeyPointsMapping
Данное решение реализует систему сопоставления координат между камерами холодильника. Модель обучается предсказывать положение точки на одной камере, имея на входе кадр с другой камеры и заданную на ней точку.
## Реализация
В качестве основы был использован следующий [подход](https://www.kaggle.com/code/fmak95/facial-keypoint-detection) с использованием Heatmap regression. 

## Установка
Поместите папку с датасетом в репозиторий
В терминале пропишите следующее

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Обучение
Запустите
```bash
python main.py
```
Полная валидация обученой модели
```bash 
python Validating.py
```