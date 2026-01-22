#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Демонстрационный скрипт для модуля компьютерного зрения
=======================================================

Показывает основные возможности модуля без запуска полного GUI.
"""

import time
import numpy as np
from computer_vision import (
    capture_screen, detect_ui_elements, UIDetector,
    analyze_screen_changes, is_new_screen_by_elements,
    create_element_sample, find_element_on_screen
)


def demo_screen_capture():
    """Screen capture demonstration"""
    print("=== Screen Capture ===")

    screenshot = capture_screen()
    if screenshot is not None:
        print(f"Screenshot captured: {screenshot.shape}")
        print(f"  Size: {screenshot.shape[1]}x{screenshot.shape[0]} pixels")
    else:
        print("Failed to capture screenshot")
        return None

    return screenshot


def demo_ui_detection(screenshot):
    """UI elements detection demonstration"""
    print("\n=== UI Elements Detection ===")

    regions = detect_ui_elements(screenshot)
    print(f"Found {len(regions)} UI elements")

    if regions:
        print("  First 3 elements:")
        for i, region in enumerate(regions[:3]):
            box = region['box']
            center = region['center']
            print(f"    {i+1}. Position: ({box[0]}, {box[1]}) Size: {box[2]}x{box[3]} Center: {center}")

    return regions


def demo_element_analysis(screenshot, regions):
    """Демонстрация анализа конкретного элемента"""
    print("\n=== Анализ конкретного элемента ===")

    if not regions:
        print("✗ Нет элементов для анализа")
        return

    # Берем первый элемент для демонстрации
    first_region = regions[0]
    center_x, center_y = first_region['center']

    print(f"Анализируем элемент в позиции ({center_x}, {center_y})")

    # Создаем детектор и анализируем клик
    detector = UIDetector(screenshot)
    element = detector.find_element_at_click(center_x, center_y)

    if element:
        box = element.box
        region_dict = element.to_dict()
        print(f"✓ Найден элемент: {box[2]}x{box[3]} пикселей")
        print(f"  Хэш: {region_dict['hash_hex'][:16]}...")
    else:
        print("✗ Элемент не найден")


def demo_screen_comparison():
    """Демонстрация сравнения экранов"""
    print("\n=== Сравнение экранов ===")

    print("Захватываем первый скриншот...")
    screen1 = capture_screen()

    print("Подождите 3 секунды, затем переключитесь на другой экран/приложение...")
    time.sleep(3)

    print("Захватываем второй скриншот...")
    screen2 = capture_screen()

    if screen1 is not None and screen2 is not None:
        # Анализируем изменения
        analysis = analyze_screen_changes(screen1, screen2)

        print("✓ Анализ изменений завершен:")
        print(f"  Элементов на экране 1: {analysis['elements_count_1']}")
        print(f"  Элементов на экране 2: {analysis['elements_count_2']}")
        print(f"  Новых элементов: {analysis['new_elements']}")
        print(f"  Удаленных элементов: {analysis['removed_elements']}")
        print(f"  Общих элементов: {analysis['common_elements']}")
        print(".2f")
        print(f"  Это новый экран: {not analysis['is_same_screen']}")

        # Альтернативная проверка
        is_new = is_new_screen_by_elements(screen2, screen1)
        print(f"  Результат is_new_screen_by_elements(): {is_new}")
    else:
        print("✗ Не удалось захватить оба скриншота")


def demo_element_tracking():
    """Демонстрация отслеживания элементов"""
    print("\n=== Отслеживание элементов ===")

    screenshot = capture_screen()
    if screenshot is None:
        print("✗ Не удалось захватить скриншот")
        return

    # Имитируем клик в центре экрана
    center_x, center_y = screenshot.shape[1] // 2, screenshot.shape[0] // 2
    print(f"Анализируем клик в центре экрана: ({center_x}, {center_y})")

    try:
        # Создаем образец элемента
        sample_metadata = create_element_sample(screenshot, (center_x, center_y))
        print("✓ Создан образец элемента")
        print(f"  Хэш региона: {sample_metadata['hash_region'][:16]}...")
        print(f"  Хэш расширенного региона: {sample_metadata['hash_extended_region'][:16]}...")

        # Имитируем поиск этого же элемента
        found_coords = find_element_on_screen(screenshot, sample_metadata)
        print(f"✓ Элемент найден в координатах: {found_coords}")

        # Проверяем точность
        distance = np.sqrt((found_coords[0] - center_x)**2 + (found_coords[1] - center_y)**2)
        print(".1f")

    except Exception as e:
        print(f"✗ Ошибка при анализе элемента: {e}")


def main():
    """Главная функция демонстрации"""
    print("Demonstration of Computer Vision Module")
    print("=" * 50)

    try:
        # Захват экрана
        screenshot = demo_screen_capture()
        if screenshot is None:
            return

        # Детекция элементов
        regions = demo_ui_detection(screenshot)

        # Анализ элемента
        demo_element_analysis(screenshot, regions)

        # Сравнение экранов
        demo_screen_comparison()

        # Отслеживание элементов
        demo_element_tracking()

        print("\n" + "=" * 50)
        print("Demonstration completed!")
        print("\nTo run the full GUI test program use:")
        print("  python test_cv_module.py")

    except KeyboardInterrupt:
        print("\n\nDemonstration interrupted by user")
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()