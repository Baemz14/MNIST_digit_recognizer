import torch
import torch.nn.functional as F

def index_box(img):
    img = img.reshape(28, 28)
    start_x, start_y = 0, 0
    end_x, end_y = 27, 27

    for i in range(28):
        if img[i, :].sum() > 0.05:
            start_y = i
            break
    for i in range(28):
        if img[:, i].sum() > 0.05:
            start_x = i
            break
    for i in range(27, -1, -1):
        if img[i, :].sum() > 0.05:
            end_y = i
            break
    for i in range(27, -1, -1):
        if img[:, i].sum() > 0.05:
            end_x = i
            break

    height = end_y - start_y
    width = end_x - start_x

    size_diff = abs(width - height)
    if width > height:
        start_y = max(0, start_y - size_diff // 2)
        end_y = min(27, end_y + size_diff // 2 + size_diff % 2)
    else:
        start_x = max(0, start_x - size_diff // 2)
        end_x = min(27, end_x + size_diff // 2 + size_diff % 2)
    height = end_y - start_y
    width = end_x - start_x
    size_diff = abs(width - height)
    if size_diff > 0:
        if width > height:
            if start_y == 0:
                end_y = min(27, end_y + size_diff)
            else:
                start_y = max(0, start_y - size_diff)
        else:
            if start_x == 0:
                end_x = min(27, end_x + size_diff)
            else:
                start_x = max(0, start_x - size_diff)
    height = end_y - start_y
    width = end_x - start_x
    size_diff = abs(width - height)

    if width < 5 or size_diff != 0:
        return 0, 0, 27, 27
    return start_x, start_y, end_x, end_y

def crop_and_center(img):
    if isinstance(img, torch.Tensor):
        img = img.reshape(28, 28)
    else:
        img = torch.tensor(img).reshape(28, 28)
    start_x, start_y, end_x, end_y = index_box(img)
    cropped_img = img[start_y:end_y+1, start_x:end_x+1]

    input_tensor = cropped_img.unsqueeze(0).unsqueeze(0).float()
    resized = F.interpolate(input_tensor, size=(20, 20), mode='bilinear', align_corners=False)
    center_img = resized.squeeze()
    return F.pad(center_img, (4, 4, 4, 4), "constant", 0)