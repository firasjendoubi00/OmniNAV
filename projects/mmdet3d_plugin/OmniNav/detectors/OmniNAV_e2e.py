"""
This module defines a modified version of the UniAD detector that
applies fixes for memory issues when saving segmentation outputs. The
original implementation would detach and remove large segmentation
results (`pts_bbox` and `args_tuple`) during inference to save GPU
memory. However, users who wish to retain these fields need to
properly detach the tensors from the computation graph and move them
to CPU to avoid excessive GPU memory usage.  This class implements
those changes: it detaches `pts_bbox` and `args_tuple` to CPU and
preserves them in `result.pkl`, while still cleaning up other heavy
intermediate outputs.

Key modifications:
  • In ``forward_train``: the duplicate visualization call has been
    removed.
  • In ``forward_test``: after the segmentation head returns its
    outputs, ``pts_bbox`` and ``args_tuple`` are detached and moved
    to CPU. They are no longer removed via ``pop_elem_in_result``.
    All other large keys are still cleaned up.

You can import and register this class to replace the original UniAD
in your training and inference pipelines.
"""

import torch
from mmcv.runner import auto_fp16
from mmdet.models import DETECTORS
import copy
from ..dense_heads.seg_head_plugin import IOU  # noqa: F401
from .OmniNAV_track import OmniNAVTrack
from mmdet.models.builder import build_head
from .visualizer import plot_all_views_and_features, plot_bev_features


@DETECTORS.register_module()
class OmniNAV(OmniNAVTrack):
  

    def __init__(
        self,
        seg_head=None,
        motion_head=None,
        occ_head=None,
        planning_head=None,
        task_loss_weight=dict(
            track=1.0,
            map=1.0,
            motion=1.0,
            occ=1.0,
            planning=1.0,
        ),
        **kwargs,
    ):
        super().__init__(**kwargs)
        # Build sub-heads if provided
        if seg_head:
            self.seg_head = build_head(seg_head)
        if occ_head:
            self.occ_head = build_head(occ_head)
        if motion_head:
            self.motion_head = build_head(motion_head)
        if planning_head:
            self.planning_head = build_head(planning_head)
        self.vis_counter = 0
        self.task_loss_weight = task_loss_weight
        assert set(task_loss_weight.keys()) == {
            "track",
            "occ",
            "motion",
            "map",
            "planning",
        }

    # Properties to check existence of sub-heads
    @property
    def with_planning_head(self):
        return hasattr(self, "planning_head") and self.planning_head is not None

    @property
    def with_occ_head(self):
        return hasattr(self, "occ_head") and self.occ_head is not None

    @property
    def with_motion_head(self):
        return hasattr(self, "motion_head") and self.motion_head is not None

    @property
    def with_seg_head(self):
        return hasattr(self, "seg_head") and self.seg_head is not None

    def forward_dummy(self, img, points):
        dummy_metas = None
        return self.forward_test(img=img, points=points, img_metas=[[dummy_metas]])

    def forward(self, return_loss=True, **kwargs):
        """Dispatch forward pass to train or test."""
        if return_loss:
            return self.forward_train(**kwargs)
        else:
            return self.forward_test(**kwargs)

    # Training forward
    @auto_fp16(apply_to=("img", "points"))
    def forward_train(
        self,
        img=None,
        points=None,
        img_metas=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        gt_inds=None,
        l2g_t=None,
        l2g_r_mat=None,
        timestamp=None,
        gt_lane_labels=None,
        gt_lane_bboxes=None,
        gt_lane_masks=None,
        gt_fut_traj=None,
        gt_fut_traj_mask=None,
        gt_past_traj=None,
        gt_past_traj_mask=None,
        gt_sdc_bbox=None,
        gt_sdc_label=None,
        gt_sdc_fut_traj=None,
        gt_sdc_fut_traj_mask=None,
        gt_segmentation=None,
        gt_instance=None,
        gt_occ_img_is_valid=None,
        sdc_planning=None,
        sdc_planning_mask=None,
        command=None,
        gt_future_boxes=None,
        **kwargs,
    ):
        """Forward pass for training across all tasks."""
        # Reshape input if temporal queue present
        img_for_net = img.clone()
        if img_for_net.dim() == 6:
            b, queue_length, n, c, h, w = img_for_net.shape
            img_for_net = img_for_net.view(b * queue_length, n, c, h, w)

        # Extract image features
        img_feats = self.extract_img_feat(img_for_net)

        # Visualize a few initial batches
        if self.vis_counter < 5:
            plot_all_views_and_features(
                original_imgs=img,
                img_feats=img_feats,
                img_metas=img_metas,
                level=0,
                batch_index=0,
            )
            self.vis_counter += 1

        losses = {}
        len_queue = img.size(1)

        # Tracking loss and outputs
        losses_track, outs_track = self.forward_track_train(
            img,
            points,
            gt_bboxes_3d,
            gt_labels_3d,
            gt_past_traj,
            gt_past_traj_mask,
            gt_inds,
            gt_sdc_bbox,
            gt_sdc_label,
            l2g_t,
            l2g_r_mat,
            img_metas,
            timestamp,
        )
        losses.update(self.loss_weighted_and_prefixed(losses_track, prefix="track"))

        # Upsample BEV for tiny model
        outs_track = self.upsample_bev_if_tiny(outs_track)
        bev_embed = outs_track["bev_embed"]
        bev_pos = outs_track["bev_pos"]

        # Keep only the last frame's meta
        img_metas = [each[len_queue - 1] for each in img_metas]

        outs_seg = {}
        # Segmentation (map) head
        if self.with_seg_head:
            losses_seg, outs_seg = self.seg_head.forward_train(
                bev_embed,
                img_metas,
                gt_lane_labels,
                gt_lane_bboxes,
                gt_lane_masks,
            )
            losses.update(self.loss_weighted_and_prefixed(losses_seg, prefix="map"))

        outs_motion = {}
        # Motion head
        if self.with_motion_head:
            ret_dict_motion = self.motion_head.forward_train(
                bev_embed,
                gt_bboxes_3d,
                gt_labels_3d,
                gt_fut_traj,
                gt_fut_traj_mask,
                gt_sdc_fut_traj,
                gt_sdc_fut_traj_mask,
                outs_track=outs_track,
                outs_seg=outs_seg,
            )
            losses.update(self.loss_weighted_and_prefixed(ret_dict_motion["losses"], prefix="motion"))
            outs_motion = ret_dict_motion["outs_motion"]
            outs_motion["bev_pos"] = bev_pos

        # Occupancy head
        if self.with_occ_head:
            if outs_motion.get("track_query", torch.empty(1, 0)).shape[1] == 0:
                # Fallback to avoid crashes with no queries
                outs_motion["track_query"] = torch.zeros((1, 1, 256), device=bev_embed.device, dtype=bev_embed.dtype)
                outs_motion["track_query_pos"] = torch.zeros((1, 1, 256), device=bev_embed.device, dtype=bev_embed.dtype)
                outs_motion["traj_query"] = torch.zeros((3, 1, 1, 6, 256), device=bev_embed.device, dtype=bev_embed.dtype)
                outs_motion["all_matched_idxes"] = [[-1]]
            losses_occ = self.occ_head.forward_train(
                bev_embed,
                outs_motion,
                gt_inds_list=gt_inds,
                gt_segmentation=gt_segmentation,
                gt_instance=gt_instance,
                gt_img_is_valid=gt_occ_img_is_valid,
            )
            losses.update(self.loss_weighted_and_prefixed(losses_occ, prefix="occ"))

        # Planning head
        if self.with_planning_head:
            outs_planning = self.planning_head.forward_train(
                bev_embed,
                outs_motion,
                sdc_planning,
                sdc_planning_mask,
                command,
                gt_future_boxes,
            )
            losses.update(self.loss_weighted_and_prefixed(outs_planning["losses"], prefix="planning"))

        # Remove NaNs
        for k, v in losses.items():
            losses[k] = torch.nan_to_num(v)
        return losses

    def loss_weighted_and_prefixed(self, loss_dict, prefix=""):
        """Apply task loss weight and prefix keys."""
        factor = self.task_loss_weight[prefix]
        return {f"{prefix}.{k}": v * factor for k, v in loss_dict.items()}

    # Inference forward
    def forward_test(
        self,
        img=None,
        points=None,
        img_metas=None,
        l2g_t=None,
        l2g_r_mat=None,
        timestamp=None,
        gt_lane_labels=None,
        gt_lane_masks=None,
        rescale=False,
        sdc_planning=None,
        sdc_planning_mask=None,
        command=None,
        gt_segmentation=None,
        gt_instance=None,
        gt_occ_img_is_valid=None,
        **kwargs,
    ):
        """Test forward function that preserves segmentation outputs."""
        # Ensure lists of metas
        for var, name in [(img_metas, "img_metas")]:
            if not isinstance(var, list):
                raise TypeError(f"{name} must be a list, but got {type(var)}")
        img = [img] if img is None else img
        points = [points] if points is None else points

        # Reset temporal BEV when new scene begins
        if img_metas[0][0]["scene_token"] != self.prev_frame_info["scene_token"]:
            self.prev_frame_info["prev_bev"] = None
        self.prev_frame_info["scene_token"] = img_metas[0][0]["scene_token"]

        # Do not use prev_bev if not in video mode
        if not self.video_test_mode:
            self.prev_frame_info["prev_bev"] = None

        # Ego pose delta
        tmp_pos = copy.deepcopy(img_metas[0][0]["can_bus"][:3])
        tmp_angle = copy.deepcopy(img_metas[0][0]["can_bus"][-1])
        if self.prev_frame_info["scene_token"] is None:
            img_metas[0][0]["can_bus"][:3] = 0
            img_metas[0][0]["can_bus"][-1] = 0
        else:
            img_metas[0][0]["can_bus"][:3] -= self.prev_frame_info["prev_pos"]
            img_metas[0][0]["can_bus"][-1] -= self.prev_frame_info["prev_angle"]
        self.prev_frame_info["prev_pos"] = tmp_pos
        self.prev_frame_info["prev_angle"] = tmp_angle

        img = img[0]
        points = points[0]
        img_metas = img_metas[0]
        timestamp = timestamp[0] if timestamp is not None else None

        # Prepare result list
        result = [dict() for _ in range(len(img_metas))]
        # Track forward
        result_track = self.simple_test_track(img, points, l2g_t, l2g_r_mat, img_metas, timestamp)
        result_track[0] = self.upsample_bev_if_tiny(result_track[0])
        bev_embed = result_track[0]["bev_embed"]

        # Segmentation forward (do not detach yet to avoid device mismatch in downstream heads)
        result_seg = [dict()]
        if self.with_seg_head:
            result_seg = self.seg_head.forward_test(
                bev_embed, gt_lane_labels, gt_lane_masks, img_metas, rescale
            )

        # Motion forward
        if self.with_motion_head:
            result_motion, outs_motion = self.motion_head.forward_test(
                bev_embed, outs_track=result_track[0], outs_seg=result_seg[0]
            )
            outs_motion['bev_pos'] = result_track[0]['bev_pos']

        # Occupancy forward
        outs_occ = {}
        if self.with_occ_head:
            occ_no_query = outs_motion['track_query'].shape[1] == 0
            outs_occ = self.occ_head.forward_test(
                bev_embed,
                outs_motion,
                no_query=occ_no_query,
                gt_segmentation=gt_segmentation,
                gt_instance=gt_instance,
                gt_img_is_valid=gt_occ_img_is_valid,
            )
            result[0]['occ'] = outs_occ

        # Planning forward
        if self.with_planning_head:
            planning_gt = dict(
                segmentation=gt_segmentation,
                sdc_planning=sdc_planning,
                sdc_planning_mask=sdc_planning_mask,
                command=command,
            )
            result_planning = self.planning_head.forward_test(
                bev_embed, outs_motion, outs_occ, command
            )
            result[0]['planning'] = dict(
                planning_gt=planning_gt,
                result_planning=result_planning,
            )

        # Remove heavy intermediate results from tracking
        pop_track_list = [
            'prev_bev', 'bev_pos', 'bev_embed', 'track_query_embeddings', 'sdc_embedding'
        ]
        result_track[0] = pop_elem_in_result(result_track[0], pop_track_list)

        # Clean up motion outputs
        if self.with_motion_head:
            result_motion[0] = pop_elem_in_result(result_motion[0])

        # Clean up occupancy outputs
        if self.with_occ_head:
            result[0]['occ'] = pop_elem_in_result(
                result[0]['occ'],
                pop_list=[
                    'seg_out_mask', 'flow_out', 'future_states_occ',
                    'pred_ins_masks', 'pred_raw_occ', 'pred_ins_logits', 'pred_ins_sigmoid'
                ]
            )

        # Now that downstream heads are done, detach and clean up segmentation outputs
        if self.with_seg_head:
            # Detach pts_bbox to CPU
            if 'pts_bbox' in result_seg[0]:
                for key, val in result_seg[0]['pts_bbox'].items():
                    if isinstance(val, torch.Tensor):
                        result_seg[0]['pts_bbox'][key] = val.detach().cpu()
            # Detach args_tuple to CPU
            if 'args_tuple' in result_seg[0]:
                new_args = []
                for itm in result_seg[0]['args_tuple']:
                    if isinstance(itm, torch.Tensor):
                        new_args.append(itm.detach().cpu())
                    else:
                        new_args.append(itm)
                result_seg[0]['args_tuple'] = tuple(new_args)
            # Clean other heavy keys but keep pts_bbox and args_tuple
            result_seg[0] = pop_elem_in_result(
                result_seg[0],
                pop_list=[
                    'logits', 'masks', 'heatmap', 'proposals', 'seg_out_mask',
                    'pred', 'pred_logits', 'pred_masks'
                ]
            )

        # Assemble final result per frame
        for i, res in enumerate(result):
            res['token'] = img_metas[i]['sample_idx']
            res.update(result_track[i])
            if self.with_motion_head:
                res.update(result_motion[i])
            if self.with_seg_head:
                res.update(result_seg[i])

        return result



def pop_elem_in_result(task_result: dict, pop_list: list = None):
    """Remove heavy keys from a result dict to save memory."""
    if task_result is None:
        return task_result
    # Always drop query-related keys and embeddings
    for k in list(task_result.keys()):
        if k.endswith('query') or k.endswith('query_pos') or k.endswith('embedding'):
            task_result.pop(k, None)
    # Drop user-specified keys
    if pop_list is not None:
        for pop_k in pop_list:
            task_result.pop(pop_k, None)
    return task_result
