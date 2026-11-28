from pathlib import Path
import cv2
import numpy as np

out = Path("images")
out.mkdir(parents=True, exist_ok=True)

samples = {
    "text_01.png": ["Первая строка текста", "Вторая строка для теста", "Третья строка здесь", "Четвёртая строка", "Пятая строка"],
    "text_02.png": ["Заголовок документа", "Строка один", "Строка два", "Строка три", "Строка четыре", "Строка пять", "Конец"],
    "text_03.png": ["Тест подсчёта строк", "Вариант шестнадцать", "Оцу и морфология", "Проверка контуров"],
}

for name, lines in samples.items():
    img = np.full((420, 700), 245, dtype=np.uint8)
    y = 60
    for line in lines:
        cv2.putText(img, line, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
        y += 60
    cv2.imwrite(str(out / name), img)

print("Тестовые картинки созданы в папке images/")