"""
Модуль для работы с изображениями и их векторными представлениями.

Модуль содержит функции для обновления текущего экрана программы,
сохранения области экрана с событием мыши и получения координат
указанного изображения на экране.
"""
import time

import cv2
from typing import Tuple, Optional, Dict

import settings
from chroma_db import chroma_db
from manager import Manager
from exceptions import ScreenCaptureError, ElementNotFoundError
from computer_vision import UIDetector, create_element_sample, find_element_on_screen


def set_sample(manager: Manager, x: int, y: int) -> str:
    """
    Сохраняет область экрана, в которой произошло событие мыши, и получает её идентификатор.

    Args:
        manager: Объект Manager для доступа к компонентам системы
        x: Координата X указателя мыши
        y: Координата Y указателя мыши

    Returns:
        str: Идентификатор образца (sample_id)

    Raises:
        ScreenCaptureError: Если текущий скриншот недоступен
        EmbeddingError: Если не удалось получить векторное представление
    """
    # Проверяем наличие скриншота
    if manager.screenshot is None:
        raise ScreenCaptureError("Текущий скриншот недоступен")

    # Используем новый API компьютерного зрения
    sample_metadata = create_element_sample(manager.screenshot, (x, y))

    # Создаем метаданные с текущим screen_id
    metadata = {'screen_id': manager.screen_id,
                'hash_region': sample_metadata['hash_region'],
                'hash_extended_region': sample_metadata['hash_extended_region']}

    sample_id = settings.generate_unique_id()
    chroma_db.create_sample(sample_id, metadata)

    # Получаем регионы для отладки
    ui_detector = UIDetector(manager.screenshot)
    regions = ui_detector.get_all_regions()

    # ДЛЯ ОТЛАДКИ. Выводим команду, сохраняем скриншот
    manager.report(green_blocks=[r['box'] for r in regions],
                   red_block=sample_metadata['box'],
                   blue_block=None)  # Для extended_region нужно получить box отдельно

    return sample_id


def get_xy(manager: Manager, metadata: Dict) -> Tuple[int, int]:
    """
    Находит координаты на экране, где расположено изображение с указанным sample_id.

    Args:
        manager: Объект Manager для доступа к компонентам системы
        sample_id: Идентификатор образца
        metadata: Векторное представление образца

    Returns:
        Tuple[int, int]: Координаты (x, y) найденного образца

    Raises:
        FileNotFoundError: Если файл образца не найден
        ScreenCaptureError: Если текущий скриншот недоступен
        ValueError: Если образец не найден на текущем экране
    """
    # Проверяем наличие элемента на экране с ожиданием
    start_wait = time.time()
    element_coords = None

    while element_coords is None and time.time() - start_wait < settings.PLAYER_ELEMENT_WAIT_TIME:
        try:
            element_coords = find_element_on_screen(manager.screenshot, metadata)
        except ElementNotFoundError:
            manager.screen_update(0)
            # time.sleep(0.3)

    if element_coords is None:
        raise ElementNotFoundError("Элемент на экране не найден")

    # Получаем регионы для отладки
    ui_detector = UIDetector(manager.screenshot)
    regions = ui_detector.get_all_regions()

    # ДЛЯ ОТЛАДКИ. Выводим команду, сохраняем скриншот
    manager.report(green_blocks=[r['box'] for r in regions])

    return element_coords

