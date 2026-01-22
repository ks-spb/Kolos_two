#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Тестовая программа для модуля компьютерного зрения
==================================================

Программа отслеживает клики мыши, определяет номер экрана и номер объекта,
по которому кликнули, и отображает результаты в таблице в реальном времени.

Запуск: python test_cv_module.py
"""

import tkinter as tk
from tkinter import ttk
import threading
import time
from typing import List, Tuple, Optional
import numpy as np
from pynput import mouse, keyboard
import cv2
from PIL import Image, ImageTk

from computer_vision import (
    capture_screen, detect_ui_elements,
    UIDetector, analyze_screen_changes, is_new_screen_by_elements, get_available_monitors
)
from manager import Manager
from settings import generate_unique_id


class CVTestApp:
    """
    Приложение для тестирования модуля компьютерного зрения.
    Отслеживает клики мыши и показывает информацию о экране и элементах.
    """

    def __init__(self):
        """Инициализация приложения"""
        self.root = tk.Tk()
        self.root.title("Тестирование модуля компьютерного зрения")
        self.root.geometry("1000x700")

        # Создаем Manager для работы с screen_id
        self.manager = Manager(action_name="test")

        # Переменные состояния
        self.monitoring = False
        self.click_data = []
        self.current_screen_id = None
        self.current_screenshot = None
        self.previous_screenshot = None
        self.selected_monitor = 0  # Выбранный монитор по умолчанию
        self.available_monitors = []

        # Создаем интерфейс
        self.create_ui()

        # Запускаем обновление экрана
        self.update_screen_info()

        print("Программа тестирования запущена!")
        print("Кликайте мышкой по элементам интерфейса для анализа.")
        print("Нажмите ESC для остановки мониторинга.")

    def create_ui(self):
        """Создание пользовательского интерфейса"""

        # Основной фрейм
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Настройки расширения
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)

        # Заголовок
        title_label = ttk.Label(main_frame, text="Тестирование модуля компьютерного зрения",
                               font=("Arial", 14, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))

        # Выбор монитора
        monitor_frame = ttk.LabelFrame(main_frame, text="Выбор монитора", padding="5")
        monitor_frame.grid(row=0, column=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0))

        ttk.Label(monitor_frame, text="Монитор:").grid(row=0, column=0, sticky=tk.W)
        self.monitor_combo = ttk.Combobox(monitor_frame, state="readonly")
        self.monitor_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(10, 0))
        self.monitor_combo.bind("<<ComboboxSelected>>", self.on_monitor_selected)

        # Кнопка обновления списка мониторов
        self.refresh_monitors_btn = ttk.Button(monitor_frame, text="Обновить",
                                             command=self.update_monitor_list)
        self.refresh_monitors_btn.grid(row=0, column=2, padx=(5, 0))

        self.update_monitor_list()

        # Информация об экране
        screen_frame = ttk.LabelFrame(main_frame, text="Информация об экране", padding="5")
        screen_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))

        # Поля информации об экране
        ttk.Label(screen_frame, text="Текущий screen_id:").grid(row=0, column=0, sticky=tk.W)
        self.screen_id_label = ttk.Label(screen_frame, text="Не определен", font=("Courier", 10))
        self.screen_id_label.grid(row=0, column=1, sticky=tk.W, padx=(10, 0))

        ttk.Label(screen_frame, text="Количество элементов:").grid(row=1, column=0, sticky=tk.W)
        self.elements_count_label = ttk.Label(screen_frame, text="0", font=("Courier", 10))
        self.elements_count_label.grid(row=1, column=1, sticky=tk.W, padx=(10, 0))

        ttk.Label(screen_frame, text="Статус экрана:").grid(row=2, column=0, sticky=tk.W)
        self.screen_status_label = ttk.Label(screen_frame, text="Анализ...", font=("Courier", 10))
        self.screen_status_label.grid(row=2, column=1, sticky=tk.W, padx=(10, 0))

        # Кнопки управления
        button_frame = ttk.Frame(screen_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=(10, 0))

        self.start_button = ttk.Button(button_frame, text="Начать мониторинг",
                                     command=self.start_monitoring)
        self.start_button.grid(row=0, column=0, padx=(0, 5))

        self.stop_button = ttk.Button(button_frame, text="Остановить мониторинг",
                                    command=self.stop_monitoring, state=tk.DISABLED)
        self.stop_button.grid(row=0, column=1, padx=(5, 0))

        self.clear_button = ttk.Button(button_frame, text="Очистить таблицу",
                                     command=self.clear_table)
        self.clear_button.grid(row=0, column=2, padx=(10, 0))

        # Таблица результатов
        table_frame = ttk.LabelFrame(main_frame, text="Результаты кликов", padding="5")
        table_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Создаем кастомную таблицу с изображениями
        self.create_custom_table(table_frame)

    def create_custom_table(self, parent):
        """Создание кастомной таблицы с поддержкой изображений"""
        # Создаем canvas и scrollbar для прокрутки
        self.canvas = tk.Canvas(parent, height=400)
        self.scrollbar = ttk.Scrollbar(parent, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        # Размещаем элементы
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        # Создаем заголовки таблицы
        headers = ["Время", "Координаты", "Screen ID", "Элемент ID", "Изображение", "Описание"]
        self.header_labels = []

        for i, header in enumerate(headers):
            if header == "Изображение":
                width = 80
            elif header == "Описание":
                width = 200
            else:
                width = 120

            label = ttk.Label(self.scrollable_frame, text=header, font=("Arial", 10, "bold"),
                            borderwidth=1, relief="solid", anchor="center")
            label.grid(row=0, column=i, sticky=(tk.W, tk.E), padx=1, pady=1)
            label.configure(width=width//10)  # Ширина в символах
            self.header_labels.append(label)

        # Список для хранения строк таблицы
        self.table_rows = []

        # Словарь для хранения изображений (чтобы они не удалялись сборщиком мусора)
        self.images = []

    def update_monitor_list(self):
        """Обновляет список доступных мониторов"""
        self.available_monitors = get_available_monitors()

        if self.available_monitors:
            # Создаем список для Combobox
            monitor_options = []
            for monitor in self.available_monitors:
                option = f"Монитор {monitor['id']}: {monitor['width']}x{monitor['height']}"
                if monitor['x'] != 0 or monitor['y'] != 0:
                    option += f" (x={monitor['x']}, y={monitor['y']})"
                monitor_options.append(option)

            self.monitor_combo['values'] = monitor_options

            # Выбираем первый монитор по умолчанию
            if self.selected_monitor < len(self.available_monitors):
                self.monitor_combo.current(self.selected_monitor)
            else:
                self.monitor_combo.current(0)
                self.selected_monitor = 0
        else:
            self.monitor_combo['values'] = ["Мониторы не найдены"]
            self.monitor_combo.current(0)

    def on_monitor_selected(self, event):
        """Обработчик выбора монитора"""
        selection = self.monitor_combo.current()
        if selection >= 0 and selection < len(self.available_monitors):
            self.selected_monitor = self.available_monitors[selection]['id']
            print(f"Выбран монитор {self.selected_monitor}")

    def update_screen_info(self):
        """Обновляет информацию об экране"""
        try:
            # Создаем новый Manager с выбранным монитором
            from manager import Manager
            temp_manager = Manager(action_name="temp")

            # Обновляем информацию об экране с выбранным монитором
            # Передаем выбранный монитор через настройки
            import settings
            original_monitor = settings.SCREEN_MONITOR_NUMBER
            settings.SCREEN_MONITOR_NUMBER = self.selected_monitor

            try:
                screen_id = temp_manager.screen_update(0)
                self.current_screen_id = screen_id
                self.current_screenshot = temp_manager.screenshot

                if screen_id:
                    self.screen_id_label.config(text=screen_id)
                else:
                    self.screen_id_label.config(text="Не определен")

                # Анализируем элементы на экране
                if self.current_screenshot is not None:
                    regions = detect_ui_elements(self.current_screenshot)
                    self.elements_count_label.config(text=str(len(regions)))

                    # Определяем статус экрана
                    if self.previous_screenshot is not None:
                        is_new = is_new_screen_by_elements(self.current_screenshot, self.previous_screenshot)
                        status = "Новый экран" if is_new else "Тот же экран"
                        self.screen_status_label.config(text=status)
                    else:
                        self.screen_status_label.config(text="Первый экран")

                    self.previous_screenshot = self.current_screenshot.copy()

            finally:
                # Восстанавливаем оригинальные настройки
                settings.SCREEN_MONITOR_NUMBER = original_monitor
                temp_manager.stop()

        except Exception as e:
            print(f"Ошибка обновления информации об экране: {e}")

        # Повторяем обновление через 1 секунду
        if self.monitoring:
            self.root.after(1000, self.update_screen_info)

    def start_monitoring(self):
        """Запуск мониторинга кликов мыши"""
        self.monitoring = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)

        # Запускаем поток для отслеживания мыши
        self.mouse_thread = threading.Thread(target=self.monitor_mouse_clicks, daemon=True)
        self.mouse_thread.start()

        # Запускаем поток для отслеживания клавиатуры (ESC для остановки)
        self.keyboard_thread = threading.Thread(target=self.monitor_keyboard, daemon=True)
        self.keyboard_thread.start()

        print("Мониторинг кликов запущен. Кликайте мышкой по элементам.")

    def stop_monitoring(self):
        """Остановка мониторинга кликов мыши"""
        self.monitoring = False
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)

        print("Мониторинг кликов остановлен.")

    def monitor_mouse_clicks(self):
        """Мониторинг кликов мыши"""
        def on_click(x, y, button, pressed):
            if pressed and self.monitoring and button == mouse.Button.left:
                self.process_click(x, y)
            return True

        with mouse.Listener(on_click=on_click) as listener:
            while self.monitoring:
                time.sleep(0.1)

    def monitor_keyboard(self):
        """Мониторинг клавиатуры для остановки по ESC"""
        def on_press(key):
            if key == keyboard.Key.esc and self.monitoring:
                self.root.after(0, self.stop_monitoring)
                return False
            return True

        with keyboard.Listener(on_press=on_press) as listener:
            while self.monitoring:
                time.sleep(0.1)

    def process_click(self, x: int, y: int):
        """Обработка клика мыши"""
        try:
            # Захватываем свежий скриншот с выбранного монитора
            current_screenshot = capture_screen(self.selected_monitor)

            if current_screenshot is None:
                print(f"Не удалось захватить скриншот с монитора {self.selected_monitor}")
                return

            # Получаем screen_id для захваченного скриншота
            from manager import Manager
            import settings

            temp_manager = Manager(action_name="click_analysis")
            original_monitor = settings.SCREEN_MONITOR_NUMBER
            settings.SCREEN_MONITOR_NUMBER = self.selected_monitor

            try:
                # Временно устанавливаем скриншот в менеджер для получения screen_id
                temp_manager.screenshot = current_screenshot
                screen_id = temp_manager.update_screen()
                current_screen_id = screen_id
            except:
                current_screen_id = f"monitor_{self.selected_monitor}"
            finally:
                settings.SCREEN_MONITOR_NUMBER = original_monitor
                temp_manager.stop()

            # Создаем детектор для анализа клика
            detector = UIDetector(current_screenshot)
            element = detector.find_element_at_click(x, y)

            # Извлекаем изображение элемента
            element_image = None
            if element and current_screenshot is not None:
                # Получаем bounding box элемента
                x_elem, y_elem, w_elem, h_elem = element.box

                # Извлекаем изображение элемента из скриншота
                element_crop = current_screenshot[y_elem:y_elem+h_elem, x_elem:x_elem+w_elem]

                if element_crop.size > 0:
                    # Преобразуем в RGB для PIL
                    element_rgb = cv2.cvtColor(element_crop, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(element_rgb)

                    # Масштабируем изображение до подходящего размера (не больше 64x64)
                    max_size = 64
                    pil_image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

                    # Создаем PhotoImage для tkinter
                    element_image = ImageTk.PhotoImage(pil_image)

                    # Сохраняем ссылку на изображение, чтобы оно не удалилось
                    self.images.append(element_image)

            # Определяем элемент
            if element:
                element_id = f"element_{hash(element.to_dict()['hash_hex']) % 10000}"
                description = f"Элемент {element.box[2]}x{element.box[3]}"
            else:
                element_id = "background"
                description = "Фон/пустое место"

            # Добавляем данные в таблицу
            timestamp = time.strftime("%H:%M:%S")
            coordinates = f"({x}, {y})"

            self.root.after(0, lambda: self.add_to_table(timestamp, coordinates,
                                                        current_screen_id or f"monitor_{self.selected_monitor}",
                                                        element_id, element_image, description))

        except Exception as e:
            print(f"Ошибка обработки клика: {e}")
            import traceback
            traceback.print_exc()

    def add_to_table(self, timestamp: str, coordinates: str, screen_id: str,
                    element_id: str, element_image, description: str):
        """Добавление данных в таблицу"""
        # Создаем новую строку
        row_num = len(self.table_rows) + 1

        # Данные для всех столбцов
        row_data = [timestamp, coordinates, screen_id, element_id, element_image, description]

        # Создаем Labels для каждого столбца
        row_labels = []
        for col, data in enumerate(row_data):
            if col == 4:  # Столбец с изображением
                if data:  # Если есть изображение
                    label = ttk.Label(self.scrollable_frame, image=data, borderwidth=1, relief="solid")
                else:
                    label = ttk.Label(self.scrollable_frame, text="Нет изображения",
                                    borderwidth=1, relief="solid", anchor="center")
            else:  # Текстовые столбцы
                label = ttk.Label(self.scrollable_frame, text=str(data),
                                borderwidth=1, relief="solid", anchor="center")

            # Настраиваем ширину в зависимости от столбца
            if col == 4:  # Изображение
                width = 80
            elif col == 5:  # Описание
                width = 200
            else:
                width = 120

            label.configure(width=width//10)  # Ширина в символах
            label.grid(row=row_num, column=col, sticky=(tk.W, tk.E), padx=1, pady=1)
            row_labels.append(label)

        # Добавляем строку в список
        self.table_rows.append(row_labels)

        # Автоматическая прокрутка к последней строке
        self.canvas.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self.canvas.yview_moveto(1.0)

    def clear_table(self):
        """Очистка таблицы"""
        # Удаляем все строки кроме заголовков
        for row_labels in self.table_rows:
            for label in row_labels:
                label.destroy()

        # Очищаем список строк и изображений
        self.table_rows.clear()
        self.images.clear()

    def run(self):
        """Запуск приложения"""
        self.root.mainloop()

    def __del__(self):
        """Очистка ресурсов"""
        if hasattr(self, 'manager'):
            self.manager.stop()


def main():
    """Главная функция"""
    app = CVTestApp()
    app.run()


if __name__ == "__main__":
    main()