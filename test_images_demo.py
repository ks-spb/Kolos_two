#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Демонстрация извлечения и отображения изображений элементов интерфейса
"""

import cv2
import numpy as np
from computer_vision import capture_screen, UIDetector
from PIL import Image


def demo_element_images():
    """Демонстрация извлечения изображений элементов"""
    print("Demonstrating element image extraction...")

    # Захватываем скриншот
    screenshot = capture_screen()
    if screenshot is None:
        print("Failed to capture screenshot")
        return

    print(f"Screenshot captured: {screenshot.shape}")

    # Детектируем элементы
    detector = UIDetector(screenshot)
    regions = detector.get_all_regions()

    print(f"Found {len(regions)} UI elements")

    if not regions:
        print("No elements found")
        return

    # Показываем первые 3 элемента по отдельности
    for i, region in enumerate(regions[:3]):
        # Получаем bounding box
        x, y, w, h = region['box']

        # Извлекаем изображение элемента
        element_img = screenshot[y:y+h, x:x+w]

        print(f"Element {i+1}: Position ({x}, {y}), Size {w}x{h}")

        # Сохраняем изображение для просмотра
        element_rgb = cv2.cvtColor(element_img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(element_rgb)

        # Масштабируем для лучшего просмотра
        pil_image.thumbnail((200, 200), Image.Resampling.LANCZOS)

        # Сохраняем во временный файл и показываем
        temp_filename = f"element_{i+1}.png"
        pil_image.save(temp_filename)
        print(f"  Saved as {temp_filename}")

        # Показываем с помощью OpenCV
        cv2.imshow(f"Element {i+1} ({w}x{h})", element_rgb)
        cv2.waitKey(2000)  # Показываем 2 секунды

    cv2.destroyAllWindows()
    print("Demo completed!")


def test_image_extraction():
    """Тест извлечения изображений элементов"""
    print("Testing image extraction functionality...")

    # Создаем тестовое изображение с несколькими элементами
    test_img = np.zeros((200, 300, 3), dtype=np.uint8)

    # Добавляем несколько цветных прямоугольников (имитируем UI элементы)
    # Красный прямоугольник
    cv2.rectangle(test_img, (50, 50), (100, 80), (0, 0, 255), -1)
    # Зеленый прямоугольник
    cv2.rectangle(test_img, (150, 100), (200, 130), (0, 255, 0), -1)
    # Синий прямоугольник
    cv2.rectangle(test_img, (100, 150), (180, 170), (255, 0, 0), -1)

    print("Created test image with 3 colored rectangles")

    # Детектируем элементы
    detector = UIDetector(test_img)
    regions = detector.get_all_regions()

    print(f"Detected {len(regions)} elements in test image")

    # Извлекаем и показываем изображения элементов
    for i, region in enumerate(regions):
        x, y, w, h = region['box']

        # Извлекаем изображение элемента
        element_img = test_img[y:y+h, x:x+w]

        print(f"Element {i+1}: Position ({x}, {y}), Size {w}x{h}")

        # Показываем элемент
        cv2.imshow(f"Extracted Element {i+1}", element_img)
        cv2.waitKey(1000)

    cv2.destroyAllWindows()
    print("Test completed!")


if __name__ == "__main__":
    print("Choose test type:")
    print("1. Test with real screenshot")
    print("2. Test with synthetic image")

    choice = input("Enter choice (1 or 2): ").strip()

    if choice == "1":
        demo_element_images()
    elif choice == "2":
        test_image_extraction()
    else:
        print("Invalid choice")