#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Computer Vision Module Demonstration Script
===========================================

Shows the main capabilities of the computer vision module without running the full GUI.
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
    """Specific element analysis demonstration"""
    print("\n=== Element Analysis ===")

    if not regions:
        print("No elements to analyze")
        return

    # Take first element for demonstration
    first_region = regions[0]
    center_x, center_y = first_region['center']

    print(f"Analyzing element at position ({center_x}, {center_y})")

    # Create detector and analyze click
    detector = UIDetector(screenshot)
    element = detector.find_element_at_click(center_x, center_y)

    if element:
        box = element.box
        region_dict = element.to_dict()
        print(f"Element found: {box[2]}x{box[3]} pixels")
        print(f"  Hash: {region_dict['hash_hex'][:16]}...")
    else:
        print("Element not found")


def demo_screen_comparison():
    """Screen comparison demonstration"""
    print("\n=== Screen Comparison ===")

    print("Capturing first screenshot...")
    screen1 = capture_screen()

    print("Wait 3 seconds, then switch to another screen/application...")
    time.sleep(3)

    print("Capturing second screenshot...")
    screen2 = capture_screen()

    if screen1 is not None and screen2 is not None:
        # Analyze changes
        analysis = analyze_screen_changes(screen1, screen2)

        print("Analysis completed:")
        print(f"  Elements on screen 1: {analysis['elements_count_1']}")
        print(f"  Elements on screen 2: {analysis['elements_count_2']}")
        print(f"  New elements: {analysis['new_elements']}")
        print(f"  Removed elements: {analysis['removed_elements']}")
        print(f"  Common elements: {analysis['common_elements']}")
        print(".2f")
        print(f"  Is new screen: {not analysis['is_same_screen']}")

        # Alternative check
        is_new = is_new_screen_by_elements(screen2, screen1)
        print(f"  is_new_screen_by_elements() result: {is_new}")
    else:
        print("Failed to capture both screenshots")


def demo_element_tracking():
    """Element tracking demonstration"""
    print("\n=== Element Tracking ===")

    screenshot = capture_screen()
    if screenshot is None:
        print("Failed to capture screenshot")
        return

    # Simulate click in screen center
    center_x, center_y = screenshot.shape[1] // 2, screenshot.shape[0] // 2
    print(f"Analyzing click in screen center: ({center_x}, {center_y})")

    try:
        # Create element sample
        sample_metadata = create_element_sample(screenshot, (center_x, center_y))
        print("Element sample created")
        print(f"  Region hash: {sample_metadata['hash_region'][:16]}...")
        print(f"  Extended region hash: {sample_metadata['hash_extended_region'][:16]}...")

        # Simulate finding the same element
        found_coords = find_element_on_screen(screenshot, sample_metadata)
        print(f"Element found at coordinates: {found_coords}")

        # Check accuracy
        distance = np.sqrt((found_coords[0] - center_x)**2 + (found_coords[1] - center_y)**2)
        print(".1f")

    except Exception as e:
        print(f"Error analyzing element: {e}")


def main():
    """Main demonstration function"""
    print("Computer Vision Module Demonstration")
    print("=" * 50)

    try:
        # Screen capture
        screenshot = demo_screen_capture()
        if screenshot is None:
            return

        # UI elements detection
        regions = demo_ui_detection(screenshot)

        # Element analysis
        demo_element_analysis(screenshot, regions)

        # Screen comparison
        demo_screen_comparison()

        # Element tracking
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