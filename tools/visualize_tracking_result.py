# ------------------------------------------------------------------------
# Copyright (c) 2023 toyota research instutute.
# ------------------------------------------------------------------------
import os
import json
import argparse
import numpy as np
from tqdm import tqdm
from mmcv import Config
from mmdet3d.datasets import build_dataset
import matplotlib.pyplot as plt
from mot_3d.data_protos import BBox
from pyquaternion import Quaternion
from nuscenes.utils.data_classes import Box
from mot_3d.visualization.visualizer2d import Visualizer2D

# import debugpy
# debugpy.listen(12345)
# print("wait debug")
# debugpy.wait_for_client()
# print("Debugger attached")

import matplotlib.pyplot as plt  
from shapely.geometry import Polygon  

import numpy as np  
  
def calculate_trajectory_metrics(gt, pred):  
    """  
    计算真实轨迹和预测轨迹之间的ADE和FDE。  
  
    参数:  
    gt (numpy.ndarray): 真实轨迹，形状为(T, 2)，其中T是时间步数，2是坐标维度（x, y）。  
    pred (numpy.ndarray): 预测轨迹，形状为(T, 2)，与gt相同。  
  
    返回:  
    tuple: 包含ADE和FDE的元组。  
    """  
    # 计算每个时间步的位移误差  
    errors = np.sqrt(np.sum((gt - pred) ** 2, axis=1))  
  
    # 计算ADE（平均位移误差）  
    ADE = np.mean(errors)  
  
    # 计算FDE（最终位移误差）  
    FDE = errors[-1]  
  
    return ADE, FDE

def calculate_iou_rotated_rectangles(vertices1, vertices2):  
    """  
    计算两个由顶点定义的旋转矩形（多边形）之间的IOU。  
    """  
    polygon1 = Polygon(vertices1[:4])  # 忽略重复的顶点  
    polygon2 = Polygon(vertices2[:4])  # 忽略重复的顶点  
    intersection = polygon1.intersection(polygon2)  
      
    if not intersection.is_valid:  
        return 0.0  
      
    area_intersection = intersection.area  
    area_polygon1 = polygon1.area  
    area_polygon2 = polygon2.area  
      
    union_area = area_polygon1 + area_polygon2 - area_intersection  
    if union_area == 0:  
        return 0.0  
    else:  
        return area_intersection / union_area 

def parse_args():
    parser = argparse.ArgumentParser(description='3D Tracking Visualization')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('--result', help='results file in pickle format')
    parser.add_argument(
        '--show-dir', help='directory where visualize results will be saved')
    args = parser.parse_args()

    return args


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)

    # import modules from plguin/xx, registry will be updated
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

    dataset = build_dataset(cfg.data.visualization)
    results = json.load(open(args.result))['results']
    sample_tokens = results.keys()
    data_infos = dataset.data_infos
    data_info_sample_tokens = [info['token'] for info in data_infos]

    pbar = tqdm(total=len(results))
    
    ADE_list = []
    FDE_list = []
    
    for sample_idx, sample_token in enumerate(sample_tokens):
        # locate the information in data_infos
        data_info_idx = data_info_sample_tokens.index(sample_token)
        sample_info = data_infos[data_info_idx]
        raw_data = dataset[data_info_idx]
        
        # create location for visualization
        scene_token = sample_info['scene_token']
        seq_dir = os.path.join(args.show_dir, scene_token)
        os.makedirs(seq_dir, exist_ok=True)

        # get the point cloud information
        pc = raw_data['points'].data[0].numpy()[:, :3]
        mask = (np.max(pc, axis=-1) < 60)
        pc = pc[mask]

        l2e_r = sample_info['lidar2ego_rotation']
        l2e_t = sample_info['lidar2ego_translation']
        e2g_r = sample_info['ego2global_rotation']
        e2g_t = sample_info['ego2global_translation']
        l2e_r = Quaternion(l2e_r).rotation_matrix
        e2g_r = Quaternion(e2g_r).rotation_matrix
        l2e, e2g = np.eye(4), np.eye(4)
        l2e[:3, :3], l2e[:3, 3] = l2e_r, l2e_t
        e2g[:3, :3], e2g[:3, 3] = e2g_r, e2g_t
        new_pcs = np.concatenate((pc,
                                  np.ones(pc.shape[0])[:, np.newaxis]),
                                  axis=1)
        pc = ((new_pcs @ l2e.T) @ e2g.T)[:, :3]

        gt_bboxes, instance_ids = sample_info['gt_boxes'], sample_info['instance_inds']
        
        # gt_trajs = sample_info['forecasting_locs'][:, :9, :]
        
        # 如果sample_info['forecasting_locs']尺度不为3，就跳过
        if sample_info['forecasting_locs'].shape[-1] != 3:
            continue
            
        trajs = sample_info['forecasting_locs'][:, :9, :]
        traj_num, ts, dim = trajs.shape
        new_trajs = trajs.reshape((traj_num * ts, dim))
        new_trajs = np.concatenate((new_trajs,
                                    np.ones(new_trajs.shape[0])[:, np.newaxis]),
                                    axis=1)
        new_trajs = ((new_trajs @ l2e.T) @ e2g.T)[:, :3].reshape((traj_num, ts, dim))
        gt_trajs = new_trajs[:, :, :2]
        
        visualizer = Visualizer2D(name=str(data_info_idx), figsize=(20, 20))
        visualizer.handler_pc(pc)

        
        frame_results = results[sample_token]
        for i, box in enumerate(frame_results):
            max_iou = 0
            
            nusc_box = Box(box['translation'], box['size'], Quaternion(box['rotation']))
            mot_bbox = BBox(
                x=nusc_box.center[0], y=nusc_box.center[1], z=nusc_box.center[2],
                w=nusc_box.wlh[0], l=nusc_box.wlh[1], h=nusc_box.wlh[2],
                o=nusc_box.orientation.yaw_pitch_roll[0]
            )
            # pred_traj = np.asarray(box['forecasting'])
            
            
            traj = np.asarray(box['forecasting'])
            traj = np.cumsum(traj, axis=0)
            # add a dummy zero beforehand
            traj = np.concatenate((np.zeros((1, 2)), traj), axis=0)
            traj += np.array(box['translation'])[:2]
            # pred_traj = traj[np.newaxis, ...]
            pred_traj = traj
            
            pred_corners = visualizer.handler_box(mot_bbox, message=box['tracking_id'].split('-')[-1], color='red')
            
            max_gt_traj = None
            for i, (gt_box, obj_id, gt_traj) in enumerate(zip(gt_bboxes, instance_ids, gt_trajs)):
                bbox = BBox(x=gt_box[0], y=gt_box[1], z=gt_box[2],
                            w=gt_box[3], l=gt_box[4], h=gt_box[5],
                            o=-(gt_box[6] + np.pi / 2))
                bbox = BBox.bbox2world(e2g @ l2e, bbox)
                gt_corners = visualizer.handler_box(bbox, linestyle='dashed', color='black')
                
                gt_pred_iou = calculate_iou_rotated_rectangles(pred_corners, gt_corners)
                # print("iou is", gt_pred_iou)
                
                if gt_pred_iou > max_iou and gt_pred_iou > 0.8:
                    max_iou = gt_pred_iou
                    max_gt_traj = gt_traj
            if max_gt_traj is not None:
                # print("gt traj is", max_gt_traj)
                # print("pred traj is", pred_traj)
                ADE, FDE = calculate_trajectory_metrics(max_gt_traj, pred_traj)  
                print(f"ADE: {ADE}")  
                print(f"FDE: {FDE}")
                ADE_list.append(ADE)
                FDE_list.append(FDE)
        pbar.update(1)
    # 求最终ADE和FDE的平均值
    final_ADE = np.mean(ADE_list)
    final_FDE = np.mean(FDE_list)
    print(f"Final ADE: {final_ADE}")
    print(f"Final FDE: {final_FDE}")
    pbar.close()


if __name__ == '__main__':
    main()