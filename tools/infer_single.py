import argparse
import json
import os
from pathlib import Path
import warnings

import numpy as np
import torch
from skimage import io

# Suppress known deprecation warnings from spconv/torch indexing that do not affect outputs
warnings.filterwarnings("ignore", message=".*non-tuple sequence for multidimensional indexing.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*torch.meshgrid.*indexing argument.*", category=UserWarning)

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import KittiDatasetMM
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils, calibration_kitti, box_utils


def build_mm_points(lidar_bin: Path) -> np.ndarray:
    """Load a KITTI .bin lidar file and format it as multimodal points expected by VirConv.

    The virtual RGB depth points are omitted; we keep only LiDAR points and tag them with modality id 2.
    Output shape: (N, 8) where the last column is the modality flag (2 for LiDAR).
    """
    pts = np.fromfile(str(lidar_bin), dtype=np.float32).reshape(-1, 4)
    mm = np.zeros((pts.shape[0], 8), dtype=np.float32)
    mm[:, 0:3] = pts[:, 0:3]
    # VirConv scales intensity of LiDAR points by 10 during depth fusion; mimic that here.
    mm[:, 3] = pts[:, 3] * 10.0
    mm[:, -1] = 2.0
    return mm


def prepare_batch(cfg_file: Path, image_path: Path, calib_path: Path, lidar_path: Path, device: torch.device, data_root: Path = None):
    """
    Load config/dataset/model inputs and return a single-item batch ready for inference.

    Notes on paths:
    - VirConv config files expect to be loaded from the tools directory (so that _BASE_CONFIG_ paths resolve).
    - We temporarily `chdir` into tools to keep relative paths intact, then switch back.
    """
    cfg_file = cfg_file.resolve()
    tools_dir = Path(__file__).parent.resolve()
    orig_cwd = Path.cwd()
    try:
        os.chdir(tools_dir)
        cfg_from_yaml_file(str(cfg_file), cfg)
    finally:
        os.chdir(orig_cwd)

    cfg.TAG = Path(cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(Path(cfg_file).parts[1:-1])

    logger = common_utils.create_logger()

    # Dataset only used for preprocessing utilities (voxelization, feature encoding, etc.)
    if data_root is not None:
        cfg.DATA_CONFIG.DATA_PATH = str(data_root.resolve())

    dataset = KittiDatasetMM(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=(tools_dir / cfg.DATA_CONFIG.DATA_PATH).resolve(),
        logger=logger,
    )

    calib = calibration_kitti.Calibration(calib_path)
    image = io.imread(str(image_path))
    img_shape = np.array(image.shape[:2], dtype=np.int32)

    points_mm = build_mm_points(lidar_path)

    data_dict = {
        'points': points_mm,
        'frame_id': Path(lidar_path).stem,
        'calib': calib,
    }

    # If no virtual (modality 1) points are present, skip multimodal splitting to avoid empty-bin errors.
    has_virtual = np.any(points_mm[:, -1] == 1)
    if has_virtual:
        data_dict['mm'] = np.ones((1, 1), dtype=np.int8)

    data_dict = dataset.prepare_data(data_dict=data_dict)
    data_dict['image_shape'] = img_shape
    data_dict['calib'] = calib

    batch_dict = dataset.collate_batch([data_dict])
    load_data_to_gpu(batch_dict)
    # Ensure tensors are on the requested device
    for k, v in list(batch_dict.items()):
        if isinstance(v, torch.Tensor):
            batch_dict[k] = v.to(device)

    return batch_dict, dataset


def format_outputs(pred_dicts, batch_dict):
    calib = batch_dict['calib'][0]
    image_shape = batch_dict['image_shape'][0]
    outputs = []
    for det in pred_dicts:
        boxes_lidar = det['pred_boxes'].cpu().numpy()
        scores = det['pred_scores'].cpu().numpy()
        labels = det['pred_labels'].cpu().numpy()

        boxes_cam = box_utils.boxes3d_lidar_to_kitti_camera(boxes_lidar, calib)
        boxes_img = box_utils.boxes3d_kitti_camera_to_imageboxes(boxes_cam, calib, image_shape=image_shape)

        for box_lidar, box_cam, box_img, score, label in zip(boxes_lidar, boxes_cam, boxes_img, scores, labels):
            if label != 1:  # Only keep Car class (label 1 in KITTI/Car setup)
                continue
            outputs.append({
                'class': 'Car',
                'score': float(score),
                'box_lidar': {
                    'x': float(box_lidar[0]), 'y': float(box_lidar[1]), 'z': float(box_lidar[2]),
                    'l': float(box_lidar[3]), 'w': float(box_lidar[4]), 'h': float(box_lidar[5]),
                    'yaw': float(box_lidar[6]),
                },
                'box_camera': {
                    'x': float(box_cam[0]), 'y': float(box_cam[1]), 'z': float(box_cam[2]),
                    'l': float(box_cam[3]), 'h': float(box_cam[4]), 'w': float(box_cam[5]),
                    'ry': float(box_cam[6]),
                },
                'box_image': {
                    'xmin': float(box_img[0]), 'ymin': float(box_img[1]),
                    'xmax': float(box_img[2]), 'ymax': float(box_img[3]),
                }
            })
    return outputs


def main():
parser = argparse.ArgumentParser(description='Single-sample inference for VirConv-L on KITTI inputs')
parser.add_argument('--image', required=True, type=Path, help='Path to KITTI image_2 PNG')
parser.add_argument('--calib', required=True, type=Path, help='Path to KITTI calibration txt')
parser.add_argument('--lidar', required=True, type=Path, help='Path to KITTI velodyne .bin')
default_cfg = Path(__file__).parent / 'cfgs' / 'models' / 'kitti' / 'VirConv-L.yaml'
parser.add_argument('--cfg_file', type=Path, default=default_cfg)
parser.add_argument('--data_root', type=Path, default=None,
                    help='Override DATA_CONFIG.DATA_PATH (root of KITTI set).')
parser.add_argument('--ckpt', type=Path, default=None,
                    help='Checkpoint path. If omitted, picks VirConv-L2.pth for spconv>=2 else VirConv-L.pth')
parser.add_argument('--cpu', action='store_true', help='Force CPU inference')
parser.add_argument('--save_vis', type=Path, default=None,
                    help='Optional output path to save image with 2D bbox overlay')
    args = parser.parse_args()

    device = torch.device('cpu') if args.cpu or not torch.cuda.is_available() else torch.device('cuda')

    # Choose a default checkpoint that matches the installed spconv version
    if args.ckpt is None:
        try:
            from pcdet.utils.spconv_utils import spconv
            spconv_ver = getattr(spconv, '__version__', '2')
        except Exception:
            spconv_ver = '2'
        default_ckpt = Path('VirConv-L2.pth') if str(spconv_ver).startswith('2') else Path('VirConv-L.pth')
        args.ckpt = default_ckpt

    batch_dict, dataset = prepare_batch(
        cfg_file=args.cfg_file,
        image_path=args.image,
        calib_path=args.calib,
        lidar_path=args.lidar,
        device=device,
        data_root=args.data_root,
    )

    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset,
    )
    try:
        model.load_params_from_file(filename=str(args.ckpt), logger=common_utils.create_logger(),
                                    to_cpu=device.type == 'cpu')
    except AssertionError as e:
        msg = str(e)
        if 'spconv version' in msg:
            raise SystemExit(
                f"[spconv mismatch] {msg}. You appear to be using spconv>=2; "
                f"use VirConv-L2.pth (spconv2) or install spconv1.x if you must use VirConv-L.pth."
            )
        raise
    model.to(device)
    model.eval()

    with torch.no_grad():
        pred_dicts, _, _ = model(batch_dict)

    outputs = format_outputs(pred_dicts, batch_dict)
    print(json.dumps(outputs, indent=2))

    if args.save_vis is not None:
        try:
            import cv2
            img = cv2.imread(str(args.image))
            for det in outputs:
                box = det['box_image']
                score = det['score']
                p1 = (int(box['xmin']), int(box['ymin']))
                p2 = (int(box['xmax']), int(box['ymax']))
                cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
                cv2.putText(img, f"{det['class']} {score:.2f}", (p1[0], max(0, p1[1]-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            args.save_vis.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_vis), img)
            print(f"Saved visualization to {args.save_vis}")
        except Exception as e:
            print(f"Failed to save visualization: {e}")


if __name__ == '__main__':
    main()
