import numpy as np

class Canvas:
    def __init__(self):
        self.width = 28
        self.height = 28
        self.pixels = np.zeros((self.height, self.width), dtype=np.float32)

        self.updated = True

    def brush(self, x, y):
        floor_x = max(0, np.floor(x-0.5).astype(int))
        floor_y = max(0, np.floor(y-0.5).astype(int))
        ceil_x = min(floor_x + 1, self.width - 1)
        ceil_y = min(floor_y + 1, self.height - 1)
        self.pixels[floor_y, floor_x] = 1.0
        self.pixels[floor_y, ceil_x] = 1.0
        self.pixels[ceil_y, floor_x] = 1.0
        self.pixels[ceil_y, ceil_x] = 1.0
        self.updated = True
    
    def get_pixel_1d(self):
        return self.pixels.flatten()

    def clear(self):
        self.pixels.fill(0)
        self.updated = True