import argparse
import torch
import os
import sys

# Add parent directory to path to allow importing apgcc modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apgcc.config import cfg, merge_from_file
from apgcc.models import build_model
import torch.nn as nn

def export_onnx(config_file, output_path, opset_version=18):
    global cfg
    cfg = merge_from_file(cfg, config_file)

    # Create model
    model = build_model(cfg, training=False)

    # Load weights if available
    if os.path.exists(cfg.TEST.WEIGHT) and cfg.TEST.WEIGHT != "":
        state_dict = torch.load(cfg.TEST.WEIGHT, map_location='cpu')
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {cfg.TEST.WEIGHT}")
    else:
        print("No weights loaded or file not found, using initialized weights.")

    model.eval()

    # Dummy input
    # Assuming input size similar to training crop size or standard size (1, 3, 512, 512)
    # The actual input size can be dynamic
    dummy_input = torch.randn(1, 3, 512, 512)

    # Export
    # We use opset_version=18 as default as it supports more recent operations
    # dynamic_axes allows input of different sizes

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    try:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            opset_version=opset_version,
            input_names=['input'],
            output_names=['pred_logits', 'pred_points', 'offset'],
            dynamic_axes={'input': {2: 'height', 3: 'width'},
                          'pred_logits': {1: 'num_points'},
                          'pred_points': {1: 'num_points'},
                          'offset': {1: 'num_points'}}
        )
        print(f"Model exported to {output_path}")
    except Exception as e:
        print(f"Export failed: {e}")
        print("Trying fallback without dynamic axes...")
        try:
             torch.onnx.export(
                model,
                dummy_input,
                output_path,
                opset_version=opset_version,
                input_names=['input'],
                output_names=['pred_logits', 'pred_points', 'offset']
            )
             print(f"Model exported to {output_path} (static shape)")
        except Exception as e:
             print(f"Export failed again: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export APGCC model to ONNX")
    parser.add_argument("-c", "--config_file", required=True, help="path to config file")
    parser.add_argument("-o", "--output", required=True, help="output onnx file path")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version")
    args = parser.parse_args()

    export_onnx(args.config_file, args.output, args.opset)
