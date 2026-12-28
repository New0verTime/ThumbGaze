import numpy as np
import cv2
from dataclasses import dataclass
from .model import L2CS_v2
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

@dataclass
class GazeResultContainer:

    pitch: np.ndarray
    yaw: np.ndarray
    landmarks: np.ndarray
    scores: np.ndarray

def gazeto3d(gaze):
    gaze_gt = np.zeros([3])
    gaze_gt[0] = -np.cos(gaze[1]) * np.sin(gaze[0])
    gaze_gt[1] = -np.sin(gaze[1])
    gaze_gt[2] = -np.cos(gaze[1]) * np.cos(gaze[0])
    return gaze_gt

def gazeto2d(gaze):
    yaw = np.arctan2(-gaze[0], -gaze[2])
    pitch = np.arcsin(np.clip(-gaze[1], -1.0, 1.0))
    return np.array([yaw, pitch])

def intersect_with_z0(center: np.ndarray, direction: np.ndarray) -> np.ndarray:
    if direction[2] == 0:
        raise ValueError("No intersection: direction vector is parallel to z=0 plane.")

    t = -center[2] / direction[2]
    intersection = center + t * direction
    intersection[2] = 0  
    return intersection / 10

def get_ignored_params(model):
    b = [model.features[0], model.features[1]]
    for i in range(len(b)):
        for module_name, module in b[i].named_modules():
            if 'bn' in module_name:
                module.eval()
            for name, param in module.named_parameters():
                yield param

def get_non_ignored_params(model):
    b = model.features[2:]
    for i in range(len(b)):
        for module_name, module in b[i].named_modules():
            if 'bn' in module_name:
                module.eval()
            for name, param in module.named_parameters():
                yield param

def get_fc_params(model):
    b = [model.fc_yaw_gaze, model.fc_pitch_gaze]
    for i in range(len(b)):
        for module_name, module in b[i].named_modules():
            for name, param in module.named_parameters():
                yield param

transformations = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(448),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def rotation_matrix_to_head_direction(R):
    """Convert rotation matrix to head pose direction vector"""
    head_direction = -R[:, 2] 
    head_direction = head_direction / np.linalg.norm(head_direction)
    return head_direction

def atoi(text):
    return int(text) if text.isdigit() else text


def prep_input_numpy(img:np.ndarray, device:str):
    if len(img.shape) == 4:
        imgs = []
        for im in img:
            imgs.append(transformations(im))
        img = torch.stack(imgs)
    else:
        img = transformations(img)

    img = img.to(device)

    if len(img.shape) == 3:
        img = img.unsqueeze(0)

    return img

def getArch(arch,bins):
    # Base network structure
    if arch == 'ResNet18':
        model = L2CS_v2( torchvision.models.resnet.BasicBlock,[2, 2,  2, 2], bins)
    elif arch == 'ResNet34':
        model = L2CS_v2( torchvision.models.resnet.BasicBlock,[3, 4,  6, 3], bins)
    elif arch == 'ResNet101':
        model = L2CS_v2( torchvision.models.resnet.Bottleneck,[3, 4, 23, 3], bins)
    elif arch == 'ResNet152':
        model = L2CS_v2( torchvision.models.resnet.Bottleneck,[3, 8, 36, 3], bins)
    else:
        if arch != 'ResNet50':
            print('Invalid value for architecture is passed! '
                'The default value of ResNet50 will be used instead!')
        model = L2CS_v2( torchvision.models.resnet.Bottleneck, [3, 4, 6,  3], bins)
    return model

