#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Быстрый тест извлечения изображений элементов"""

import cv2
import numpy as np
from computer_vision import UIDetector
from PIL import Image, ImageTk

# Создаем тестовое изображение
test_img = np.zeros((100, 150, 3), dtype=np.uint8)
cv2.rectangle(test_img, (20, 20), (50, 50), (0, 255, 0), -1)  # Зеленый квадрат

# Детектируем элементы
detector = UIDetector(test_img)
element = detector.find_element_at_click(35, 35)  # Клик в центре квадрата

if element:
    x, y, w, h = element.box
    element_crop = test_img[y:y+h, x:x+w]

    # Преобразуем для PIL
    element_rgb = cv2.cvtColor(element_crop, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(element_rgb)
    pil_image.thumbnail((64, 64), Image.Resampling.LANCZOS)

    print(f'Element extracted successfully: {pil_image.size}')
    print('Image extraction test passed!')
else:
    print('Element not found')