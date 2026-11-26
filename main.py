import os
from datetime import datetime
import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Lab2_Media')
FILTER = 'Медианный фильтр + Серый мир'


def gray_world(img):
    pixels = img.astype(np.float32)
    means = pixels.mean(axis=(0, 1))
    target = means.mean()
    gains = np.ones(3, dtype=np.float32)
    np.divide(target, means, out=gains, where=means > 0)
    return np.clip(pixels * gains, 0, 255).astype(np.uint8)


def main():
    name = input('Введите имя файла для обработки: ').strip()
    path = os.path.join(ROOT, 'data', 'input', name)
    out = os.path.join(ROOT, 'data', 'output', 'result.jpg')
    status = 'Успешно'
    try:
        if not name or name != os.path.basename(name):
            raise FileNotFoundError
        with open(path, 'r+b') as f:
            data = f.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('Не удалось прочитать изображение')
        filtered = cv2.medianBlur(img, 5)
        result = gray_world(filtered)
        ok, encoded = cv2.imencode('.jpg', result)
        if not ok:
            raise OSError('Не удалось сохранить изображение')
        with open(out, 'wb') as f:
            f.write(encoded.tobytes())
        print('Успех! Изображение сохранено в', out)
    except FileNotFoundError:
        status = 'Файл не найден'
        print('Ошибка: Файл не найден')
    except PermissionError:
        status = 'Ошибка доступа'
        print(f'Ошибка: Нет прав на чтение файла {name}. Обратитесь к администратору')
    except (OSError, ValueError, cv2.error) as e:
        status = 'Ошибка обработки или сохранения'
        print('Ошибка:', e)
    try:
        log = os.path.join(ROOT, 'logs', 'history.txt')
        with open(log, 'a', encoding='UTF-8') as f:
            f.write(f'[{datetime.now():%Y-%m-%d %H:%M:%S}] '
                    f'Файл: {name} | Фильтр: {FILTER} | Статус: {status}\n')
    except OSError as e:
        print('Ошибка записи журнала:', e)


if __name__ == '__main__':
    main()
