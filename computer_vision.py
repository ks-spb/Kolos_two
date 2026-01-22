#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Модуль компьютерного зрения (Computer Vision Module)
===================================================

Объединенный модуль для всех функций компьютерного зрения в системе автоматизации.
Предоставляет высокоуровневый API для работы с изображениями, детекции UI элементов
и поиска визуальных соответствий.

Основные компоненты:
- Захват скриншотов экрана
- Детекция элементов пользовательского интерфейса
- Вычисление хэшей изображений (pHash/dHash)
- Поиск визуальных соответствий на экране
- Работа с образцами элементов интерфейса

API модуля:
-----------

ВХОДНЫЕ ДАННЫЕ:
- screenshot: np.ndarray - изображение экрана в формате BGR
- coordinates: Tuple[int, int] - координаты точки на экране (x, y)
- sample_metadata: Dict - метаданные образца с хэшами
- hash_vector: np.ndarray - вектор хэша изображения (64 бита)

ВЫХОДНЫЕ ДАННЫЕ:
- screen_id: str - уникальный идентификатор экрана
- element_coordinates: Tuple[int, int] - координаты найденного элемента (x, y)
- sample_id: str - уникальный идентификатор образца
- regions: List[Dict] - список найденных регионов UI с их bounding boxes
- hash_hex: str - хэш изображения в hex формате (16 символов)
"""

import cv2
import time
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import mss

import settings
from hash_function import compute_dhash_vector, dhash_vector_to_hex, hex_to_dhash_vector, cosine_similarity
from exceptions import ScreenCaptureError, ElementNotFoundError


# ============================================================================
# ОСНОВНЫЕ КЛАССЫ ДЛЯ РАБОТЫ С ИЗОБРАЖЕНИЯМИ
# ============================================================================

class ScreenCaptureError(Exception):
    """Класс для ошибок захвата экрана"""
    pass


class ScreenCapturer:
    """
    Класс для захвата скриншотов с экрана.

    ВХОД: monitor_number (int) - номер монитора (по умолчанию 0)
    ВЫХОД: изображение в формате NumPy BGR
    """

    def __init__(self, monitor_number: int = 0):
        """
        Инициализация захвата экрана для указанного монитора.

        Args:
            monitor_number (int): Номер монитора (по умолчанию 0 - основной монитор)
        """
        self.monitor_number = monitor_number
        self.monitor = None
        self.sct = None
        self.hash_base_img = None

        self._initialize_capture()

    def _initialize_capture(self):
        """Инициализация средства захвата экрана и проверка монитора."""
        try:
            # Проверяем существование указанного монитора
            with mss.mss() as sct:
                if self.monitor_number >= len(sct.monitors):
                    raise ScreenCaptureError(
                        f"Монитор с номером {self.monitor_number} не существует. "
                        f"Доступны мониторы с номерами от 0 до {len(sct.monitors) - 1}"
                    )
                self.monitor = sct.monitors[self.monitor_number]

            # Инициализация средства захвата
            self.sct = mss.mss()

        except Exception as e:
            raise ScreenCaptureError(f"Ошибка инициализации захвата экрана: {str(e)}")

    def capture(self, region: dict = None) -> Optional[np.ndarray]:
        """
        Делает скриншот заданной области экрана.

        ВХОД:
            region (dict): Словарь с параметрами области захвата
                          (например, {"top": 0, "left": 0, "width": 1920, "height": 1080}).
                          Если None, захватывается весь монитор.

        ВЫХОД:
            Optional[np.ndarray]: Изображение экрана в формате NumPy (BGR) или None при ошибке.
        """
        if region is None:
            region = self.monitor

        try:
            # Делаем снимок экрана
            scr_img = self.sct.grab(region)

            # Преобразуем в NumPy массив
            img = np.asarray(scr_img)

            # Конвертируем RGB → BGR (если используется OpenCV)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            return img

        except Exception as e:
            print(f"Ошибка при создании скриншота: {e}")
            return None

    def __del__(self):
        """Закрытие соединения при удалении объекта"""
        if hasattr(self, 'sct') and self.sct:
            self.sct.close()


# ============================================================================
# ДЕТЕКЦИЯ ЭЛЕМЕНТОВ ИНТЕРФЕЙСА
# ============================================================================

# Константы для адаптивной бинаризации
BLOCK_SIZE = 15  # Размер окна (должен быть нечетным)
C_MEAN = 3  # Смещение от среднего значения

# Настройки фильтра регионов
IOU_THRESHOLD = 0.5  # порог IoU для объединения пересекающихся прямоугольников
DIST_X_THRESHOLD = 4  # макс. горизонтальное расстояние между прямоугольниками
DIST_Y_THRESHOLD = 1  # макс. вертикальное расстояние между прямоугольниками
MIN_BOX_SIZE = 1  # минимальная ширина/высота прямоугольника

# Настройки алгоритма первичного поиска регионов
MIN_BOX_AREA = 37  # Минимальная площадь, при которой бокс не объединяется

# Порог схожести изображений
MIN_SIMILARITY_THRESHOLD = 0.72  # Минимальное совпадение (85%)


class UIRegion:
    """
    Представляет один регион (bounding box) пользовательского интерфейса и его хэш.

    Атрибуты:
        box (Tuple[int, int, int, int]): Координаты (x, y, w, h).
        dhash (np.ndarray): Хэш изображения внутри региона.
    """

    def __init__(self, box: Tuple[int, int, int, int], image: np.ndarray):
        """
        Инициализирует регион и вычисляет dhash.

        ВХОД:
            box (Tuple[int, int, int, int]): Прямоугольник (x, y, w, h).
            image (np.ndarray): Полное BGR-изображение, откуда берется подизображение.
        """
        self.box = box

        x, y, w, h = box
        self.dhash = compute_dhash_vector(image[y:y + h, x:x + w])

    def similarity_score(self, other_hash: np.ndarray) -> float:
        """
        Вычисляет схожесть между текущим хэшем и переданным.

        ВХОД:
            other_hash (np.ndarray): Внешний вектор хэша (64-битный).

        ВЫХОД:
            float: Схожесть в диапазоне [0, 1] (1 - полное совпадение).
        """
        return cosine_similarity(self.dhash, other_hash)

    def to_dict(self) -> Dict:
        """
        Преобразует регион в словарь для удобства работы.

        ВЫХОД:
            Dict: Словарь с координатами и хэшем региона.
        """
        return {
            'box': self.box,
            'hash_hex': dhash_vector_to_hex(self.dhash),
            'center': (self.box[0] + self.box[2] // 2, self.box[1] + self.box[3] // 2)
        }


class UIDetector:
    """
    Класс для детекции элементов пользовательского интерфейса на изображении.

    ВХОД: screenshot (np.ndarray) - изображение экрана в формате BGR
    ВЫХОД: список найденных регионов UI
    """

    def __init__(self, image: np.ndarray):
        """
        Инициализирует детектор UI по изображению.

        ВХОД:
            image (np.ndarray): BGR-изображение для анализа.
        """
        self.original_image = image
        boxes = self._detect_ui_elements()  # Поиск регионов содержащих элементы
        self.regions: List[UIRegion] = [
            UIRegion(box, image) for box in boxes
        ]

    def _detect_ui_elements(self) -> List[Tuple[int, int, int, int]]:
        """
        Поиск на изображении регионов содержащих элементы интерфейса.

        ВЫХОД:
            List[Tuple[int, int, int, int]]: Список прямоугольников (x, y, w, h) найденных элементов.
        """

        def refine_boxes(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
            """
            Фильтрует и объединяет bounding boxes для лучшего выделения объектов.

            1. Удаляет вложенные боксы (оставляет только внешние).
            2. Объединяет близко расположенные боксы на основе IoU и расстояний.
            3. Исключает слишком маленькие боксы, чтобы убрать шум.

            ВХОД:
                boxes (List[Tuple[int, int, int, int]]): Список bounding boxes (x, y, w, h).

            ВЫХОД:
                List[Tuple[int, int, int, int]]: Отфильтрованные и объединенные bounding boxes.
            """
            def is_inside(inner, outer):
                """Проверяет, вложен ли один bounding box внутрь другого."""
                xi, yi, wi, hi = inner
                xo, yo, wo, ho = outer
                return xi > xo and yi > yo and xi + wi < xo + wo and yi + hi < yo + ho

            def iou(box1, box2):
                """Вычисляет коэффициент пересечения областей (Intersection over Union, IoU)."""
                x1, y1, w1, h1 = box1
                x2, y2, w2, h2 = box2

                # Вычисляем границы пересечения
                xi1, yi1 = max(x1, x2), max(y1, y2)
                xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
                inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
                union_area = w1 * h1 + w2 * h2 - inter_area
                return inter_area / union_area if union_area > 0 else 0

            def are_close(box1, box2, dx_thresh, dy_thresh):
                """Проверяет, находятся ли два bounding box рядом друг с другом."""
                x1, y1, w1, h1 = box1
                x2, y2, w2, h2 = box2

                # Горизонтальный и вертикальный зазор
                horiz_gap = max(x2 - (x1 + w1), x1 - (x2 + w2), 0)
                vert_gap = max(y2 - (y1 + h1), y1 - (y2 + h2), 0)
                return horiz_gap < dx_thresh and vert_gap < dy_thresh

            def merge_boxes(box1, box2):
                """Объединяет два bounding box в один."""
                x1, y1, w1, h1 = box1
                x2, y2, w2, h2 = box2

                # Создаем новый объединенный bounding box
                x_min = min(x1, x2)
                y_min = min(y1, y2)
                x_max = max(x1 + w1, x2 + w2)
                y_max = max(y1 + h1, y2 + h2)
                return (x_min, y_min, x_max - x_min, y_max - y_min)

            # Удаляем вложенные bounding boxes (оставляем только внешние)
            boxes = [box for i, box in enumerate(boxes)
                     if not any(is_inside(box, other) for j, other in enumerate(boxes) if i != j)]

            # Объединяем близкие bounding boxes
            merged = []
            while boxes:
                base = boxes.pop(0)
                changed = True
                while changed:
                    changed = False
                    i = 0
                    while i < len(boxes):
                        # Проверяем IoU и расстояние между боками
                        if iou(base, boxes[i]) > IOU_THRESHOLD or are_close(base, boxes[i], DIST_X_THRESHOLD,
                                                                            DIST_Y_THRESHOLD):
                            base = merge_boxes(base, boxes.pop(i))
                            changed = True
                            i = 0
                        else:
                            i += 1

                # Добавляем только достаточно большие боксы
                if base[2] >= MIN_BOX_SIZE and base[3] >= MIN_BOX_SIZE:
                    merged.append(base)

            return merged

        st = time.time()

        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)  # Переводим изображение в оттенки серого
        gray = cv2.GaussianBlur(gray, (7, 7), 0)  # Чем больше размер ядра, тем сильнее сглаживание

        # Адаптивная бинаризация для всего изображения
        binary_image = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, BLOCK_SIZE, C_MEAN
        )

        binary_image = 255 - binary_image  # Инверсия бинарного изображения

        # Поиск контуров
        contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        # Перевод контуров в регионы
        bounding_boxes = [cv2.boundingRect(cnt) for cnt in contours]

        # Удаление регионов с большой площадью
        filtered_boxes = [box for box in bounding_boxes if box[2] * box[3] < 5000]

        # Если ширина слишком большая относительно высоты (w/h > 10) или наоборот
        filtered_boxes = [box for box in filtered_boxes if 0.4 < (box[2] / box[3]) < 20]

        # Фильтрует и объединяет bounding boxes
        blocks = refine_boxes(filtered_boxes)

        return blocks

    def find_element_at_click(self, click_x: int, click_y: int) -> Optional[UIRegion]:
        """
        Анализирует клик: ищет ближайший элемент интерфейса.

        ВХОД:
            click_x (int): Координата X клика.
            click_y (int): Координата Y клика.

        ВЫХОД:
            Optional[UIRegion]: Найденный регион или None.
        """

        def find_nearest_region(click_x: int, click_y: int) -> UIRegion:
            """
            Ищет ближайший bounding box к клику.

            ВХОД:
                click_x (int): Координата X клика.
                click_y (int): Координата Y клика.

            ВЫХОД:
                UIRegion: Найденный ближайший регион.
            """
            if not self.regions:
                raise ValueError("Невозможно выполнить операцию: список регионов пуст.")

            def distance_to_box(cx: int, cy: int, x: int, y: int, w: int, h: int) -> float:
                # Находим ближайшую точку на границе прямоугольника
                nearest_x = np.clip(cx, x, x + w)
                nearest_y = np.clip(cy, y, y + h)
                return np.hypot(nearest_x - cx, nearest_y - cy)

            distances = [distance_to_box(click_x, click_y, *region.box) for region in self.regions]
            nearest_index = int(np.argmin(distances))
            return self.regions[nearest_index]

        nearest_region = find_nearest_region(click_x, click_y)
        x, y, w, h = nearest_region.box
        area = w * h

        if area < MIN_BOX_AREA:
            nearest_region = self._merge_nearby_regions(nearest_region, merge_distance=20)
        return nearest_region

    def _merge_nearby_regions(self, target_region: UIRegion, merge_distance: int) -> UIRegion:
        """
        Объединяет соседние регионы в пределах merge_distance.

        ВХОД:
            target_region (UIRegion): Исходный регион.
            merge_distance (int): Расстояние для объединения.

        ВЫХОД:
            UIRegion: Объединенный регион.
        """
        cx = target_region.box[0] + target_region.box[2] // 2
        cy = target_region.box[1] + target_region.box[3] // 2

        merged_boxes = []
        for region in self.regions:
            # Проверка: находится ли центр в пределах MERGE_DISTANCE от границы этого бокса
            x, y, w, h = region.box
            nearest_x = np.clip(cx, x, x + w)
            nearest_y = np.clip(cy, y, y + h)
            dist = np.hypot(cx - nearest_x, cy - nearest_y)

            if dist <= merge_distance:
                merged_boxes.append((x, y, w, h))

        if not merged_boxes:
            return target_region

        # Объединение в один бокс
        min_x = min(x for x, y, w, h in merged_boxes)
        min_y = min(y for x, y, w, h in merged_boxes)
        max_x = max(x + w for x, y, w, h in merged_boxes)
        max_y = max(y + h for x, y, w, h in merged_boxes)

        # Возвращаем новый регион
        return UIRegion((min_x, min_y, max_x - min_x, max_y - min_y), self.original_image)

    def find_matching_regions(self, hash_hex: str) -> List[UIRegion]:
        """
        Ищет регионы с максимальным совпадением по хэшу.

        ВХОД:
            hash_hex (str): Хэш изображения в шестнадцатеричном формате (16 символов).

        ВЫХОД:
            List[UIRegion]: Список регионов с максимальным совпадением, проходящих порог схожести.
        """
        binary_hash = hex_to_dhash_vector(hash_hex)  # Конвертируем hex → бинарный

        # Вычисляем схожесть для каждого региона
        similarity_scores = [(region, region.similarity_score(binary_hash)) for region in self.regions]

        # Находим максимальное совпадение
        if not similarity_scores:
            return []

        best_similarity = max(similarity_scores, key=lambda r: r[1])[1]
        if best_similarity < MIN_SIMILARITY_THRESHOLD:
            return []
        # Возвращаем только регионы, которые проходят минимальный порог
        return [region for region, score in similarity_scores if score == best_similarity]

    def find_by_extended_context(self, regions: List[UIRegion], hash_hex: str) -> Optional[UIRegion]:
        """
        Перебирает регионы, расширяет их и ищет лучшее совпадение с учетом контекста.

        ВХОД:
            regions List[UIRegion]: Регионы для поиска.
            hash_hex (str): Хэш изображения в шестнадцатеричном формате (16 символов).

        ВЫХОД:
            Optional[UIRegion]: Регион с максимальным совпадением или None.
        """
        similarity_scores = []
        for region in regions:
            extended_region = self._merge_nearby_regions(region, 30)  # Расширенный регион
            binary_hash = hex_to_dhash_vector(hash_hex)  # Конвертируем hex → бинарный
            score = extended_region.similarity_score(binary_hash)  # Результат сравнения
            similarity_scores.append((region, score))  # Регион добавляем исходный

        if not similarity_scores:
            return None

        # Находим максимальное совпадение
        sort_similarity = sorted(similarity_scores, key=lambda r: r[1])
        if sort_similarity[-1][1] < MIN_SIMILARITY_THRESHOLD - 0.2:
            return None  # Если не проходит порог схожести

        return sort_similarity[-1][0]

    def get_all_regions(self) -> List[Dict]:
        """
        Возвращает все найденные регионы в удобном формате.

        ВЫХОД:
            List[Dict]: Список словарей с информацией о регионах.
        """
        return [region.to_dict() for region in self.regions]


# ============================================================================
# ВЫСОКОУРОВНЕВЫЕ ФУНКЦИИ КОМПЬЮТЕРНОГО ЗРЕНИЯ
# ============================================================================

def capture_screen(monitor_number: int = 0) -> Optional[np.ndarray]:
    """
    Захватывает скриншот экрана.

    ВХОД:
        monitor_number (int): Номер монитора (по умолчанию 0).

    ВЫХОД:
        Optional[np.ndarray]: Изображение экрана в формате BGR или None при ошибке.
    """
    try:
        capturer = ScreenCapturer(monitor_number)
        return capturer.capture()
    except ScreenCaptureError:
        return None


def detect_ui_elements(screenshot: np.ndarray) -> List[Dict]:
    """
    Обнаруживает элементы пользовательского интерфейса на скриншоте.

    ВХОД:
        screenshot (np.ndarray): Изображение экрана в формате BGR.

    ВЫХОД:
        List[Dict]: Список найденных элементов UI с их координатами и хэшами.
    """
    detector = UIDetector(screenshot)
    return detector.get_all_regions()


def create_element_sample(screenshot: np.ndarray, coordinates: Tuple[int, int]) -> Dict:
    """
    Создает образец элемента интерфейса по координатам клика.

    ВХОД:
        screenshot (np.ndarray): Изображение экрана в формате BGR.
        coordinates (Tuple[int, int]): Координаты клика (x, y).

    ВЫХОД:
        Dict: Метаданные образца с хэшами основного и расширенного регионов.
    """
    detector = UIDetector(screenshot)
    region = detector.find_element_at_click(*coordinates)

    if not region:
        raise ElementNotFoundError("Не удалось найти элемент интерфейса в указанных координатах")

    # Создаем расширенный регион для контекста
    extended_region = detector._merge_nearby_regions(region, 30)

    return {
        'hash_region': region.to_dict()['hash_hex'],
        'hash_extended_region': extended_region.to_dict()['hash_hex'],
        'coordinates': coordinates,
        'box': region.box
    }


def find_element_on_screen(screenshot: np.ndarray, sample_metadata: Dict) -> Tuple[int, int]:
    """
    Находит элемент на экране по метаданным образца.

    ВХОД:
        screenshot (np.ndarray): Текущее изображение экрана в формате BGR.
        sample_metadata (Dict): Метаданные образца с хэшами.

    ВЫХОД:
        Tuple[int, int]: Координаты центра найденного элемента (x, y).

    Raises:
        ElementNotFoundError: Если элемент не найден на экране.
    """
    # Извлечение хэшей
    hash_region = sample_metadata['hash_region']
    hash_extended_region = sample_metadata['hash_extended_region']

    detector = UIDetector(screenshot)

    # Ищем регионы подходящие на образец
    best_regions = detector.find_matching_regions(hash_region)

    if not best_regions:
        raise ElementNotFoundError("Элемент на экране не найден")

    if len(best_regions) > 1:
        # Если найдено несколько похожих регионов, используем контекст
        region = detector.find_by_extended_context(best_regions, hash_extended_region)
        best_regions = [region] if region else []

    if not best_regions:
        raise ElementNotFoundError("Элемент на экране не найден (с учетом контекста)")

    # Вычисляем центр найденного элемента
    x, y, w, h = best_regions[0].box
    center_x = x + w // 2
    center_y = y + h // 2

    return center_x, center_y


def compute_image_hash(image: np.ndarray) -> str:
    """
    Вычисляет хэш изображения для дальнейшего сравнения.

    ВХОД:
        image (np.ndarray): Изображение в формате BGR.

    ВЫХОД:
        str: Хэш изображения в hex формате (16 символов).
    """
    hash_vector = compute_dhash_vector(image)
    return dhash_vector_to_hex(hash_vector)


def compare_image_hashes(hash1: str, hash2: str) -> float:
    """
    Сравнивает два хэша изображений.

    ВХОД:
        hash1 (str): Первый хэш в hex формате.
        hash2 (str): Второй хэш в hex формате.

    ВЫХОД:
        float: Схожесть в диапазоне [0, 1] (1 - полное совпадение).
    """
    vec1 = hex_to_dhash_vector(hash1)
    vec2 = hex_to_dhash_vector(hash2)
    return cosine_similarity(vec1, vec2)


def get_available_monitors() -> List[Dict]:
    """
    Получает список доступных мониторов.

    ВЫХОД:
        List[Dict]: Список словарей с информацией о мониторах:
            - id: индекс монитора
            - width: ширина
            - height: высота
            - x: координата X
            - y: координата Y
    """
    try:
        import mss
        with mss.mss() as sct:
            monitors = []
            for i, monitor in enumerate(sct.monitors):
                monitors.append({
                    'id': i,
                    'width': monitor['width'],
                    'height': monitor['height'],
                    'x': monitor['left'],
                    'y': monitor['top']
                })
            return monitors
    except Exception as e:
        print(f"Ошибка при получении списка мониторов: {e}")
        return []


def analyze_screen_changes(screenshot1: np.ndarray, screenshot2: np.ndarray) -> Dict:
    """
    Анализирует изменения между двумя скриншотами на основе количества UI элементов.

    ВХОД:
        screenshot1 (np.ndarray): Первый скриншот в формате BGR.
        screenshot2 (np.ndarray): Второй скриншот в формате BGR.

    ВЫХОД:
        Dict: Статистика изменений между экранами:
            - elements_count_1: количество элементов на первом экране
            - elements_count_2: количество элементов на втором экране
            - new_elements: количество новых элементов
            - removed_elements: количество удаленных элементов
            - common_elements: количество общих элементов
            - change_ratio: коэффициент изменения (0-1)
            - is_same_screen: булево значение - является ли это тем же экраном
    """
    # Детектируем элементы на обоих скриншотах
    detector1 = UIDetector(screenshot1)
    detector2 = UIDetector(screenshot2)

    regions1 = detector1.get_all_regions()
    regions2 = detector2.get_all_regions()

    elements_count_1 = len(regions1)
    elements_count_2 = len(regions2)

    # Преобразуем регионы в множества хэшей для сравнения
    hashes1 = set(region['hash_hex'] for region in regions1)
    hashes2 = set(region['hash_hex'] for region in regions2)

    # Находим общие и уникальные элементы
    common_hashes = hashes1.intersection(hashes2)
    new_hashes = hashes2 - hashes1
    removed_hashes = hashes1 - hashes2

    common_elements = len(common_hashes)
    new_elements = len(new_hashes)
    removed_elements = len(removed_hashes)

    # Вычисляем коэффициент изменения
    total_elements = max(elements_count_1 + elements_count_2, 1)  # избегаем деления на 0
    change_ratio = (new_elements + removed_elements) / total_elements

    # Определяем, является ли это тем же экраном
    # Если изменений меньше 30% и есть хотя бы один общий элемент
    is_same_screen = change_ratio < 0.3 and common_elements > 0

    return {
        'elements_count_1': elements_count_1,
        'elements_count_2': elements_count_2,
        'new_elements': new_elements,
        'removed_elements': removed_elements,
        'common_elements': common_elements,
        'change_ratio': change_ratio,
        'is_same_screen': is_same_screen
    }


def is_new_screen_by_elements(current_screenshot: np.ndarray,
                            previous_screenshot: np.ndarray,
                            min_change_threshold: float = 0.3) -> bool:
    """
    Определяет, является ли текущий скриншот новым экраном по количеству элементов.

    ВХОД:
        current_screenshot (np.ndarray): Текущий скриншот в формате BGR.
        previous_screenshot (np.ndarray): Предыдущий скриншот для сравнения.
        min_change_threshold (float): Минимальный порог изменения (0-1).
                                    Если изменений больше этого порога, считается новым экраном.

    ВЫХОД:
        bool: True если это новый экран, False если тот же.
    """
    analysis = analyze_screen_changes(previous_screenshot, current_screenshot)
    return not analysis['is_same_screen'] or analysis['change_ratio'] >= min_change_threshold