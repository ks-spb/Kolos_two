#!/usr/bin/env python
# -*- coding: utf-8 -*-

from computer_vision import get_available_monitors

monitors = get_available_monitors()
print(f'Found {len(monitors)} monitors')
for monitor in monitors:
    print(f'  Monitor {monitor["id"]}: {monitor["width"]}x{monitor["height"]} at ({monitor["x"]}, {monitor["y"]})')