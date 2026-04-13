# Example file showing a basic pg "game loop"
import pygame as pg
import torch
from canvas import Canvas
from digit_nn import DigitNN
from digit_cnn import DigitCNN
import torchvision.transforms as T
import numpy as np
import pandas as pd
from pathlib import Path
from utils import crop_and_center

def is_n_pressed(key_pressed):
    for i in range(10):
        if key_pressed[pg.K_0 + i]:
            return i
    return -1

canvas = Canvas()
model = DigitCNN()
weights_path = "model_weights/cnn_v0.pth"
model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))

is_n_down = [False] * 10
save_img = []
save_y = []

is_space_down = False
is_showing_X = False

# pg setup
pg.init()
screen = pg.display.set_mode((720, 720))
clock = pg.time.Clock()
running = True
pg.font.init()
my_font = pg.font.SysFont('Arial', 80) # Big and bold

mouse_last_down = np.array([-1, -1])
mouse_down = False

while running:
    # poll for events
    # pg.QUIT event means the user clicked X to close your window
    for event in pg.event.get():
        if event.type == pg.QUIT:
            running = False

    # fill the screen with a color to wipe away anything from last frame
    screen.fill("black")

    # RENDER YOUR GAME HERE
    x, y = pg.mouse.get_pos()
    if not mouse_down:
        if pg.mouse.get_pressed()[0]:  # left mouse button
            mouse_last_down = np.array([x, y])
            mouse_down = True
    else:
        if not pg.mouse.get_pressed()[0]:  # left mouse button released
            mouse_down = False

        canvas.brush((x / 720.0) * canvas.width, (y / 720.0) * canvas.height)

        mouse_last_down = np.array([x, y])

    if canvas.updated:
        img_array = canvas.pixels if not is_showing_X else crop_and_center(canvas.pixels).detach().numpy()
        rgb_array = np.stack([(img_array * 255).astype(np.uint8)] * 3, axis=-1)
        small_surf = pg.surfarray.make_surface(rgb_array.swapaxes(0, 1))
        large_surf = pg.transform.scale(small_surf, (720, 720))
        screen.blit(large_surf, (0, 0))

        predicted_digit = int(torch.argmax(model.forward(crop_and_center(canvas.pixels))))
        prediction_text = f"Guess: {predicted_digit}"
        text_surface = my_font.render(prediction_text, True, (255, 255, 255))
        screen.blit(text_surface, (50, 600))

    key_pressed = pg.key.get_pressed()
    if key_pressed[pg.K_r]:
        canvas.clear()
    if key_pressed[pg.K_SPACE] and not is_space_down:
        is_space_down = True
        is_showing_X = True
    if not key_pressed[pg.K_SPACE]:
        is_space_down = False
        is_showing_X = False

    n_pressed = is_n_pressed(key_pressed)
    if n_pressed != -1 and not is_n_down[n_pressed]:
        is_n_down[n_pressed] = True
        save = crop_and_center(canvas.pixels)
        save_img.append(save)
        save_y.append(n_pressed)
        print(f"Saved image for digit {n_pressed}")
    elif n_pressed == -1:
        is_n_down = [False] * 10

    # flip() the display to put your work on screen
    pg.display.flip()

    clock.tick(60)  # limits FPS to 60

if len(save_img) > 0:
    flatten_img = [img.flatten() for img in save_img]
    saves = torch.concat((torch.tensor(save_y).unsqueeze(1), torch.stack(flatten_img)), dim=1)
    df = pd.DataFrame(saves.cpu().detach().numpy())
    path = Path("drawn_output")
    file_count = sum(1 for x in path.glob("*") if x.is_file())
    df.to_csv(f"drawn_output/drawing_output_{file_count}.csv", index=False, header=False)
    print(f"Saved {saves.shape[0]} drawings")

pg.quit()