"""Chapter 8, Lab 3: Polar coordinates, image coordinates, and bounding boxes.

Run:  python lab3_polar_images_boxes.py
"""
import math


def to_polar(x, y):
    """(x, y) -> (r, theta) with theta in (-pi, pi]; atan2 handles every
    quadrant (a plain atan(y/x) does not)."""
    return math.hypot(x, y), math.atan2(y, x)


def to_cartesian(r, theta):
    return r * math.cos(theta), r * math.sin(theta)


def image_to_cartesian(row, col, height):
    """Image pixel (row, col), origin top-left, rows increasing downward
    -> Cartesian (x, y) with y increasing upward."""
    return col, (height - 1) - row


def cartesian_to_image(x, y, height):
    return (height - 1) - y, x                   # (row, col)


def box_area(box):
    x_min, y_min, x_max, y_max = box
    return max(0, x_max - x_min) * max(0, y_max - y_min)


def box_center(box):
    x_min, y_min, x_max, y_max = box
    return (x_min + x_max) / 2, (y_min + y_max) / 2


def iou(a, b):
    """Intersection over union of two axis-aligned boxes
    (x_min, y_min, x_max, y_max)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union else 0.0


def normalize_box(box, width, height):
    """Pixel coordinates -> fractions of the image size (0 to 1)."""
    x_min, y_min, x_max, y_max = box
    return (x_min / width, y_min / height, x_max / width, y_max / height)


def main():
    print("=== Polar coordinates ===")
    r, th = to_polar(3, 4)
    print(f"(3, 4)  -> r = {r}, theta = {th:.4f} rad = {math.degrees(th):.2f} deg")
    x, y = to_cartesian(2, math.radians(60))
    print(f"(r=2, 60 deg) -> ({x:.4f}, {y:.4f})")
    for pt in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        print(f"  {str(pt):<9} theta = {math.degrees(math.atan2(pt[1], pt[0])):7.1f} deg")
    print("atan(y/x) misses the quadrant: atan(-1/-1) =",
          round(math.degrees(math.atan(1)), 1), "deg for (-1, -1)")
    z = complex(3, 4)
    print("complex 3+4i: |z| =", abs(z), ", angle =", round(math.atan2(z.imag, z.real), 4))

    print("\n=== Image coordinates (480 rows) ===")
    print("pixel row 100, col 30 ->", image_to_cartesian(100, 30, 480))
    print("and back              ->", cartesian_to_image(30, 379, 480))

    print("\n=== Bounding boxes ===")
    a, b = (0, 0, 4, 4), (2, 2, 6, 6)
    print("areas:", box_area(a), box_area(b), "| centers:", box_center(a), box_center(b))
    print("IoU of overlapping boxes :", round(iou(a, b), 4), "= 1/7")
    print("IoU of identical boxes   :", iou(a, a))
    print("IoU of disjoint boxes    :", iou((0, 0, 1, 1), (2, 2, 3, 3)))
    print("normalized (640x480)     :", normalize_box((64, 48, 320, 240), 640, 480))


if __name__ == "__main__":
    main()
