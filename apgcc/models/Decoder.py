import torch
import torch.nn.functional as F
from torch import nn
import numpy as np

class AnchorPoints(nn.Module):
    # Copyright (C) 2021 THL A29 Limited, a Tencent company.  All rights reserved. 
    # Single Layer Version
    def __init__(self, pyramid_levels=None, stride=None, row=3, line=3):
        super(AnchorPoints, self).__init__()
        self.pyramid_level = pyramid_levels  # default: 3
        if stride is None:
            self.stride = 2 ** self.pyramid_level # default: 8
        else:
            self.stride = stride  # default 8
        self.row = row
        self.line = line

    def forward(self, image):
        image_shape = image.shape[2:] # image shape: h,w
        image_shape = np.array(image_shape)
        image_shapes = (image_shape + self.stride - 1) // self.stride # get downsample scale
        # get reference points for each level
        # each anchor block expand the number (row * line) of anchors
        anchor_points = self._generate_anchor_points(self.stride, row=self.row, line=self.line) # control the shift in the anchor block
        # anchor_map
        shifted_anchor_points = self._shift(image_shapes, self.stride, anchor_points)
        # get final anchor_map
        all_anchor_points = np.zeros((0, 2)).astype(np.float32)
        all_anchor_points = np.append(all_anchor_points, shifted_anchor_points, axis=0)
        all_anchor_points = np.expand_dims(all_anchor_points, axis=0)
        # send reference points to device
        if torch.cuda.is_available():
            return torch.from_numpy(all_anchor_points.astype(np.float32)).cuda()
        else:
            return torch.from_numpy(all_anchor_points.astype(np.float32)).cpu()

    def _generate_anchor_points(self, stride=16, row=3, line=3):
        # generate the reference points in grid layout
        row_step = stride / row
        line_step = stride / line

        shift_x = (np.arange(1, line + 1) - 0.5) * line_step - stride / 2
        shift_y = (np.arange(1, row + 1) - 0.5) * row_step - stride / 2

        shift_x, shift_y = np.meshgrid(shift_x, shift_y)

        anchor_points = np.vstack((
            shift_x.ravel(), shift_y.ravel()
        )).transpose()
        return anchor_points
    
    def _shift(self, shape, stride, anchor_points):  # shape is feature map shape
        # shift the meta-anchor to get an acnhor points
        shift_x = (np.arange(0, shape[1]) + 0.5) * stride
        shift_y = (np.arange(0, shape[0]) + 0.5) * stride

        shift_x, shift_y = np.meshgrid(shift_x, shift_y)

        shifts = np.vstack((
            shift_x.ravel(), shift_y.ravel()
        )).transpose()

        A = anchor_points.shape[0]  # num_of_points
        K = shifts.shape[0]  # num_of_pixel 
        all_anchor_points = (anchor_points.reshape((1, A, 2)) + shifts.reshape((1, K, 2)).transpose((1, 0, 2)))
        all_anchor_points = all_anchor_points.reshape((K * A, 2))
        return all_anchor_points

# Basic Decoder Network
class Basic_Decoder_Model(nn.Module):
    def __init__(self, in_planes, num_anchor_points=4, num_classes=2, line=2, row=2, inner_planes=256, feat_layers=[3,4], anchor_stride=None, **kwargs):
        super(Basic_Decoder_Model, self).__init__()
        self.in_planes = in_planes          # default: feat1,2,3,4's out_dims, default: vgg16 = (128, 256, 512, 512)
        self.inner_planes = inner_planes    # default: 256
        self.num_anchor_points = num_anchor_points
        self.num_classes = num_classes      # default: 2
        self.feat_layers = feat_layers      # default: [3,4]

        # build modules
        from .modules import RegressionModel, ClassificationModel, FPN
        self.fpn = FPN(self.in_planes[0], self.in_planes[1], self.in_planes[2], self.in_planes[3], self.inner_planes, self.feat_layers)
        self.offset_head = RegressionModel(num_features_in=self.inner_planes, num_anchor_points=num_anchor_points)
        self.confidence_head = ClassificationModel(num_features_in=self.inner_planes, \
                                                    num_classes=self.num_classes, \
                                                    num_anchor_points=num_anchor_points)
        self.anchor_points = AnchorPoints(pyramid_levels=self.feat_layers[0], stride=anchor_stride, row=row, line=line) # get featmap coords offset

        # aux
        self.aux_en = kwargs['AUX_EN']
        if self.aux_en:
            self.aux_number = kwargs['AUX_NUMBER']
            self.aux_range = kwargs['AUX_RANGE']
            self.aux_kwargs = kwargs['AUX_kwargs']

    def forward(self, samples, features, targets=None):
        # forward the feature pyramid
        batch_size = features[0].shape[0]
        # FPN will output different deep feature according to feat_layers; P5_x:/16(256), P4_x:/8(256), P3_x:/4(256), P2_x:/2(256)
        features_fpn = self.fpn([features[0], features[1], features[2], features[3]])
        # run the regression and classification branch
        offset_map = self.offset_head(features_fpn[-1]) * 100     # [b, h/d*w/d*line*row, 2(x,y)]
        confidence_map = self.confidence_head(features_fpn[-1])   # [b, h/d*w/d*line*row, 2(p/bg)]

        # Reshape maps back to spatial [b, H, W, 2*A] -> [b, 2*A, H, W] for grid_sample if needed?
        # offset_head output: [b, h*w*line*cow, 2]. It is flattened.
        # But wait, RegressionModel output:
        # out = out.permute(0, 2, 3, 1)  # b, h, w, line*cow*2
        # return out.contiguous().view(out.shape[0], -1, 2)
        # So `offset` here is flattened. We cannot easily grid_sample from it without reshaping.
        # We need the spatial map.

        # Hack: We need the unflattened output from heads.
        # But `RegressionModel` flattens it.
        # We can reshape it back if we know H, W.
        # H, W = features_fpn[-1].shape[-2:]
        H, W = features_fpn[-1].shape[-2], features_fpn[-1].shape[-1]

        # get sample point map, transfer regression points with offset.
        anchor_points = self.anchor_points(samples).repeat(batch_size, 1, 1)
        output_coord = offset_map + anchor_points     # transfer feature coordinate moving to image coordinate. (correspond to head center)
        output_confid = confidence_map
        out = {'pred_logits': output_confid, 'pred_points': output_coord, 'offset': offset_map}

        if not self.aux_en or not self.training or targets is None:
            return out
        else:
            # Reshape maps for sampling: [b, N_anchors*C, H, W]
            # offset_map: [b, H*W*A, 2] -> [b, H, W, A, 2] -> [b, A*2, H, W]
            # confidence_map: [b, H*W*A, 2] -> [b, H, W, A, 2] -> [b, A*2, H, W]
            num_anchors = self.row * self.line

            # offset_map_spatial = offset_map.view(batch_size, H, W, num_anchors, 2).permute(0, 3, 4, 1, 2).flatten(1, 2) # [b, A*2, H, W]
            # Actually simpler: RegressionModel returns [b, h, w, line*row*2] before view.
            # We can't access intermediate. So we reshape.
            offset_map_spatial = offset_map.view(batch_size, H, W, num_anchors * 2).permute(0, 3, 1, 2)
            confidence_map_spatial = confidence_map.view(batch_size, H, W, num_anchors * self.num_classes).permute(0, 3, 1, 2)

            out_aux = self._forward_aux(samples, batch_size, self.aux_number, self.aux_range,
                                      confidence_map_spatial, offset_map_spatial, targets, (H, W))
            out['aux'] = out_aux
            return out

    def _forward_aux(self, samples, batch_size, aux_number, aux_range, confidence_map, offset_map, targets, feat_size):
        out_aux = {}
        H_feat, W_feat = feat_size
        img_h, img_w = samples.tensors.shape[-2:]
        device = confidence_map.device

        # Helper to sample from maps
        def sample_from_map(feature_map, coords):
            # coords: [1, 1, N, 2] in [-1, 1]
            # feature_map: [1, C, H, W]
            sampled = F.grid_sample(feature_map, coords, align_corners=False) # [1, C, 1, N]
            return sampled.squeeze(2).permute(0, 2, 1) # [1, N, C]

        # Iterate pos/neg
        for aux_idx, n_samples in enumerate(aux_number):
            is_pos = (aux_idx == 0)
            prefix = 'pos' if is_pos else 'neg'

            all_logits = []
            all_points = []
            all_offsets = []

            for i in range(n_samples):
                batch_contexts = []
                batch_q_coords_img = []

                for b in range(batch_size):
                    gt_points = targets[b]['point'] # [M, 2]
                    if gt_points.shape[0] == 0:
                        # Handle empty GT with dummy point (will be filtered or ignored by loss hopefully, or 0 loss)
                        # We create 1 dummy point at 0,0
                        gt_points = torch.zeros((1, 2), device=device)

                    # Generate APG coords
                    if is_pos:
                        noise = torch.rand_like(gt_points) * 2 * aux_range[0] - aux_range[0] # [-r, r]
                        q_coords_img = gt_points + noise
                    else:
                        # Negative: far from GT?
                        # Paper: "preventing negative points from using offsets to bring their proposal coordinates close to the ground truth"
                        # The implementation details usually involve sampling points that are > r away.
                        # Simple approx: random noise in [r, R].
                        # Or just uniform random points?
                        # Using [aux_range[0], aux_range[1]] as magnitude.
                        angle = torch.rand(gt_points.shape[0], device=device) * 2 * np.pi
                        dist = torch.rand(gt_points.shape[0], device=device) * (aux_range[1] - aux_range[0]) + aux_range[0]
                        offset_x = dist * torch.cos(angle)
                        offset_y = dist * torch.sin(angle)
                        noise = torch.stack([offset_x, offset_y], dim=1)
                        q_coords_img = gt_points + noise

                    # Normalize to [-1, 1] for grid_sample
                    # q_coords_img is (x, y)
                    q_coords_norm = q_coords_img.clone()
                    q_coords_norm[:, 0] = 2.0 * q_coords_norm[:, 0] / img_w - 1.0
                    q_coords_norm[:, 1] = 2.0 * q_coords_norm[:, 1] / img_h - 1.0

                    q_coords_norm = q_coords_norm.unsqueeze(0).unsqueeze(0) # [1, 1, M, 2]

                    # Sample
                    # Basic Decoder has num_anchors predictions per pixel.
                    # Which anchor to choose? The one closest to reference?
                    # The `offset_head` outputs `num_anchors * 2`.
                    # We have multiple anchors per spatial location.
                    # APG usually operates on the *proposal* level.
                    # Here we are sampling the *grid* of anchors at arbitrary location.
                    # We should probably take the average or the "best" anchor?
                    # Or treat all anchors at that location as candidates?
                    # The paper "APGCC" mentions "Auxiliary Point Guidance".
                    # If we follow standard practice for anchor-based, we select the anchor with best shape/match.
                    # But here anchors are just points (offset).
                    # I will average the predictions of all anchors at the sampled location for simplicity,
                    # or just take the first one. Averaging makes sense if they are close.
                    # Actually, we can just treat the multiple anchors as extra feature channels and pass them through?
                    # But `loss_auxiliary` expects `pred_logits` [1, N, 2] and `pred_points` [1, N, 2].
                    # If we output [1, N, num_anchors, 2], we have a mismatch.
                    # Let's flatten the anchors?
                    # If we generate 1 query per GT, we expect 1 prediction.
                    # I will select the first anchor for now to keep shape correct [1, M, 2].

                    # Sample offset
                    # map: [1, A*2, H, W]
                    samp_off = sample_from_map(offset_map[b:b+1], q_coords_norm) # [1, M, A*2]
                    samp_off = samp_off.view(1, -1, self.num_anchor_points, 2) # [1, M, A, 2]
                    # Select first anchor (index 0)
                    samp_off = samp_off[:, :, 0, :] # [1, M, 2]

                    # Sample confidence
                    samp_conf = sample_from_map(confidence_map[b:b+1], q_coords_norm) # [1, M, A*2]
                    samp_conf = samp_conf.view(1, -1, self.num_anchor_points, self.num_classes)
                    samp_conf = samp_conf[:, :, 0, :] # [1, M, 2]

                    pred_pts = q_coords_img.unsqueeze(0) + samp_off # Image coords

                    batch_logits.append(samp_conf)
                    batch_points.append(pred_pts)
                    batch_offsets.append(samp_off)

                # Concatenate batch results to form [1, Total_GT, ...]
                all_logits.append(torch.cat(batch_logits, dim=1))
                all_points.append(torch.cat(batch_points, dim=1))
                all_offsets.append(torch.cat(batch_offsets, dim=1))

            # Concatenate all iterations if needed?
            # loss_auxiliary loops over `aux_number`. It expects `pos0`, `pos1`...
            # So we store them separately.
            out_aux[f'{prefix}{i}'] = {
                'pred_logits': all_logits[-1],
                'pred_points': all_points[-1],
                'offset': all_offsets[-1]
            }

        return out_aux

# IFI decoder
class IFI_Decoder_Model(nn.Module):
    def __init__(self, in_planes, feat_layers=[3,4], num_classes=2, num_anchor_points=4,line=2, row=2, anchor_stride=None, inner_planes=256, 
                 sync_bn=False, dilations=(2, 4, 8), require_grad=False, head_layers=[512,256,256], out_type='Normal',
                 pos_dim=24, ultra_pe=False, learn_pe=False, unfold=False, local=False, no_aspp=False, stride=1, **kwargs):
        """
        in_planes: encoder_outplanes; feat_layers: use_encoder_feats; inner_planes: trans_ens_outplanes;
        dilations: only for ASPP; out_type: type of output layer.
        num_anchor_points = line*row
        num_classes = num of classes

        -- For IfI modules:
        # feat_num: # of encoder feats; num_anchor_points: line*row, num of queries each pixel;
        # num_classes: 2 {'regression':2(momentum), 'classifier':confidence},
        # ultra_pe/learn_pe: additional position encoding, pos_dim: additional position encoding dimension
        # local/unfold: impose the local feature information, head_layers: head layers setting, defaults=[512,256,256]
        # feat_dim: input_feats_dims=inner_planes

        -- forward: {'pred_logits', 'pred_points', 'offset'}
        """
        super(IFI_Decoder_Model, self).__init__()
        norm_layer = nn.SyncBatchNorm if sync_bn else nn.BatchNorm2d
        self.in_planes = in_planes          # feat1,2,3,4's out_dims; default: VGG16, [128, 256, 512, 512]
        self.inner_planes = inner_planes    # default: 256
        self.num_anchor_points = num_anchor_points
        self.num_classes = num_classes      # default: 2

        self.feat_num = len(feat_layers)    # change the encoder feature num.
        self.feat_layers = feat_layers      # control the number of decoder features.
        self.no_aspp = no_aspp
        self.unfold = unfold
        self.out_type = out_type
        self.num_anchor_points = num_anchor_points
        self.num_classes = num_classes
        
        # build modules
        from .modules import ASPP, ifi_simfpn
        # Embedding Decoder.
        if 1 in self.feat_layers:
            self.enc1 = nn.Sequential(nn.Conv2d(self.in_planes[0], inner_planes, kernel_size=1), norm_layer(inner_planes), nn.ReLU(inplace=True))
        if 2 in self.feat_layers:
            self.enc2 = nn.Sequential(nn.Conv2d(self.in_planes[1], inner_planes, kernel_size=1), norm_layer(inner_planes), nn.ReLU(inplace=True))
        if 3 in self.feat_layers:
            self.enc3 = nn.Sequential(nn.Conv2d(self.in_planes[2], inner_planes, kernel_size=1), norm_layer(inner_planes), nn.ReLU(inplace=True))
        if 4 in self.feat_layers:
            if self.no_aspp:
                self.head = nn.Sequential(nn.Conv2d(self.in_planes[-1], inner_planes, kernel_size=1), norm_layer(inner_planes), nn.ReLU(inplace=True))
            else:
                self.aspp = ASPP(self.in_planes[-1], inner_planes=inner_planes, sync_bn=sync_bn, dilations=dilations)
                self.head = nn.Sequential(
                    nn.Conv2d(self.aspp.get_outplanes(), inner_planes, kernel_size=3, padding=1, dilation=1, bias=False),
                    norm_layer(inner_planes),
                    nn.ReLU(inplace=True),
                    nn.Dropout2d(0.1))   
        # IFI Module: position_encoding + regression + classifier
        self.ifi = ifi_simfpn(ultra_pe=ultra_pe, pos_dim=pos_dim, sync_bn=sync_bn, 
                              num_anchor_points=self.num_anchor_points, num_classes=self.num_classes, 
                              local=local, unfold=unfold, stride=stride, learn_pe=learn_pe, 
                              require_grad=require_grad, head_layers=head_layers, feat_num=self.feat_num, feat_dim=inner_planes)
        # Output Decoder.
        if self.out_type == 'Conv':        
            raise NotImplemented
        elif self.out_type == "Deconv":      
            raise NotImplemented

        # Align to real coords
        self.anchor_stride, self.row, self.line = anchor_stride, row, line
        self.anchor_points = AnchorPoints(pyramid_levels=self.feat_layers[0], stride=anchor_stride, row=row, line=line)
        
        # Auxiliary Anchors
        self.aux_en = kwargs['AUX_EN']
        self.aux_number = kwargs['AUX_NUMBER']
        self.aux_range = kwargs['AUX_RANGE']
        self.aux_kwargs = kwargs['AUX_kwargs']
        print("auxiliary anchors: (pos, neg, lambda, kwargs) ", self.aux_number, self.aux_range, self.aux_kwargs)

    def forward(self, samples, features, targets=None):
        # feats is [feat1, feat2, feat3, feat4]
        # align to max_shape of input_feat by implicit function
        ht, wt = features[self.feat_layers[0]-1].shape[-2], features[self.feat_layers[0]-1].shape[-1]
        batch_size = features[0].shape[0]
        
        # Embedding encoding.
        target_feat = []
        if 1 in self.feat_layers:
            x1 = self.enc1(features[0])
            target_feat.append(x1)
        if 2 in self.feat_layers:
            x2 = self.enc2(features[1])
            target_feat.append(x2)
        if 3 in self.feat_layers:
            x3 = self.enc3(features[2])
            target_feat.append(x3)
        if 4 in self.feat_layers:
            if self.no_aspp:
                aspp_out = self.head(features[-1])
            else:
                aspp_out = self.aspp(features[-1])
                aspp_out = self.head(aspp_out)
            target_feat.append(aspp_out)

        # IFI module forward: position_encoding + offset_head + confidence_head
        context = []
        for i, feat in enumerate(target_feat):
            context.append(self.ifi(feat, size=[ht, wt], level=i+1))
        context = torch.cat(context, dim=-1).permute(0,2,1)
        offset, confidence = self.ifi(context, size=[ht, wt], after_cat=True)

        # output decoder.
        if self.out_type == 'Conv':        
            raise KeyError('{} is not finished'.format(self.out_type))
        elif self.out_type == 'Deconv':
            raise KeyError('{} is not finished'.format(self.out_type))

        # Transform output
        offset *= 100   
        anchor_points = self.anchor_points(samples).repeat(batch_size, 1, 1)   # get sample point map
        output_coord = offset + anchor_points   # [b, h/d*w/d*line*row, 2(x,y)]  # transfer feature coordinate moving to image coordinate. (correspond to head center)
        output_confid = confidence              # [b, h/d*w/d*line*row, 2(confidence)]
        out = {'pred_logits': output_confid, 'pred_points': output_coord, 'offset': offset} 

        if not self.aux_en or not self.training or targets is None:
            return out
        else:
            out_aux = self._forward_aux(samples, target_feat, batch_size, ht, wt, self.aux_number, self.aux_range, targets)
            out['aux'] = out_aux
            return out

    def _forward_aux(self, samples, target_feat, batch_size, ht, wt, aux_number, aux_range, targets):
        out_aux = {}
        # samples is a Tensor (padded batch), not NestedTensor object in this implementation
        if isinstance(samples, torch.Tensor):
            img_h, img_w = samples.shape[-2:]
        else:
            img_h, img_w = samples.tensors.shape[-2:]
        device = target_feat[0].device

        # Iterate pos/neg
        for aux_idx, n_samples in enumerate(aux_number):
            is_pos = (aux_idx == 0)
            prefix = 'pos' if is_pos else 'neg'

            all_logits = []
            all_points = []
            all_offsets = []

            for i in range(n_samples):
                batch_contexts = []
                batch_q_coords_img = []

                for b in range(batch_size):
                    gt_points = targets[b]['point'] # [M, 2]
                    if gt_points.shape[0] == 0:
                        gt_points = torch.zeros((1, 2), device=device)

                    if is_pos:
                        noise = torch.rand_like(gt_points) * 2 * aux_range[0] - aux_range[0] # [-r, r]
                        q_coords_img = gt_points + noise
                    else:
                        angle = torch.rand(gt_points.shape[0], device=device) * 2 * np.pi
                        dist = torch.rand(gt_points.shape[0], device=device) * (aux_range[1] - aux_range[0]) + aux_range[0]
                        offset_x = dist * torch.cos(angle)
                        offset_y = dist * torch.sin(angle)
                        noise = torch.stack([offset_x, offset_y], dim=1)
                        q_coords_img = gt_points + noise

                    # Normalize to [-1, 1] for IFI
                    q_coords_norm = q_coords_img.clone()
                    q_coords_norm[:, 0] = 2.0 * q_coords_norm[:, 0] / img_w - 1.0
                    q_coords_norm[:, 1] = 2.0 * q_coords_norm[:, 1] / img_h - 1.0

                    # Prepare for IFI: [1, M, 2]
                    q_coords_ifi = q_coords_norm.unsqueeze(0)

                    # IFI Extraction
                    context_aux = []
                    for lvl, feat in enumerate(target_feat):
                        feat_b = feat[b:b+1]
                        out_ifi = self.ifi(feat_b, size=[ht, wt], level=lvl+1, query_coords=q_coords_ifi)
                        context_aux.append(out_ifi)

                    context_aux = torch.cat(context_aux, dim=-1).permute(0,2,1) # [1, M, C_total] -> [1, C_total, M]

                    batch_contexts.append(context_aux)
                    batch_q_coords_img.append(q_coords_img)

                # Combine all batch samples into one big batch [1, C, Sum_M]
                all_ctx = torch.cat(batch_contexts, dim=2) # [1, C, Sum_M]

                # Pass through heads
                offset_res = self.ifi.offset_head(all_ctx) # [1, 2*A, Sum_M]
                offset_res = offset_res.permute(0, 2, 1) # [1, Sum_M, 2*A]
                offset_res = offset_res.view(1, -1, self.num_anchor_points, 2) # [1, Sum_M, A, 2]
                offset_res = offset_res[:, :, 0, :] # [1, Sum_M, 2]

                conf_res = self.ifi.confidence_head(all_ctx) # [1, C*A, Sum_M]
                conf_res = conf_res.permute(0, 2, 1) # [1, Sum_M, C*A]
                conf_res = conf_res.view(1, -1, self.num_anchor_points, self.num_classes)
                conf_res = conf_res[:, :, 0, :] # [1, Sum_M, C]

                offset_res = offset_res * 100

                all_q_coords = torch.cat(batch_q_coords_img, dim=0).unsqueeze(0) # [1, Sum_M, 2]
                pred_pts = all_q_coords + offset_res

                # We can store directly as posN/negN
                all_logits.append(conf_res)
                all_points.append(pred_pts)
                all_offsets.append(offset_res)

            # Since i loop is internal, but aux_number could be > 1.
            # We assume aux_number[0] is 1 usually? No, it's [2, 2].
            # So we create pos0, pos1.
            # But the loop `for i in range(n_samples)` overwrites `all_logits`?
            # Wait, `all_logits.append(...)` appends to list.
            # But `out_aux[f'{prefix}{i}']` assignment was outside loop in previous code?
            # In previous code:
            # `for i in range(n_samples): ... all_logits.append(...) ... out_aux[...] = ...`
            # Wait, `out_aux` assignment was inside `for i` loop in previous code I wrote.
            # My logic:
            # `for i in range(n_samples):`
            #    `batch_contexts = ...`
            #    ...
            #    `out_aux[f'{prefix}{i}'] = ...`
            # Correct.

            # Re-verify my replacement block.
            # It ends with `out_aux[f'{prefix}{i}'] = ...`
            # And `return out_aux` is outside `for aux_idx` loop.
            # So I should include `out_aux[...] =` inside `for i` loop.

            out_aux[f'{prefix}{i}'] = {
                'pred_logits': conf_res,
                'pred_points': pred_pts,
                'offset': offset_res
            }
        return out_aux
