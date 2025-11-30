#!/usr/bin/env python3
"""
Comprehensive ONNX Model Inspection for DeepStream Custom Parsers

This script analyzes your ONNX model to extract all information needed for
creating a custom DeepStream parser. It provides detailed analysis of:

- Input/Output tensor specifications
- Data type and shape analysis
- Likely model type detection
- Coordinate system identification
- Confidence score format detection
- DeepStream configuration recommendations

Usage:
    python inspect_onnx.py path/to/your_model.onnx [--sample-inference]

Options:
    --sample-inference: Run sample inference to analyze value ranges
"""

import sys
import onnxruntime as ort
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional


def analyze_tensor_shape(shape: List[int], name: str) -> dict:
    """Analyze tensor shape and provide interpretation."""
    analysis = {
        'shape': shape,
        'num_dims': len(shape),
        'interpretation': 'unknown',
        'likely_format': 'unknown',
        'confidence': 'low'
    }

    if len(shape) == 2:
        batch, features = shape
        if features == 4:
            analysis.update({
                'interpretation': 'bounding boxes',
                'likely_format': 'corner or center coordinates',
                'confidence': 'high'
            })
        elif features > 10:
            analysis.update({
                'interpretation': 'class probabilities/logits',
                'likely_format': f'{features} classes including background',
                'confidence': 'high'
            })
        elif 4 < features <= 10:
            analysis.update({
                'interpretation': 'mixed data',
                'likely_format': 'boxes + scores or custom format',
                'confidence': 'medium'
            })

    elif len(shape) == 3:
        batch, dim1, dim2 = shape
        if dim1 == 4 and dim2 > 1:
            analysis.update({
                'interpretation': 'transposed boxes',
                'likely_format': '[batch, 4, detections]',
                'confidence': 'high'
            })
        elif dim2 == 4 and dim1 > 1:
            analysis.update({
                'interpretation': 'standard boxes',
                'likely_format': '[batch, detections, 4]',
                'confidence': 'high'
            })
        elif max(dim1, dim2) > 10:
            analysis.update({
                'interpretation': 'flattened detection output',
                'likely_format': 'YOLO-style combined tensor',
                'confidence': 'medium'
            })

    elif len(shape) == 4:
        analysis.update({
            'interpretation': 'feature map',
            'likely_format': 'spatial feature map [batch, channels, height, width]',
            'confidence': 'high'
        })

    return analysis


def detect_coordinate_system(sample_values: np.ndarray) -> dict:
    """Analyze sample values to detect coordinate system."""
    if sample_values.size == 0:
        return {'system': 'unknown', 'confidence': 'none'}

    min_val, max_val = float(sample_values.min()), float(sample_values.max())

    # Normalized coordinates (0-1)
    if 0.0 <= min_val <= 0.2 and 0.8 <= max_val <= 1.0:
        return {
            'system': 'normalized (0-1)',
            'scaling': 'multiply by image dimensions',
            'confidence': 'high'
        }

    # Absolute coordinates (pixels)
    elif min_val >= 0 and max_val > 100:
        return {
            'system': 'absolute pixels',
            'scaling': 'no scaling needed',
            'confidence': 'high'
        }

    # Unclear
    else:
        return {
            'system': 'unclear',
            'scaling': 'needs investigation',
            'confidence': 'low'
        }


def detect_box_format(sample_boxes: np.ndarray) -> str:
    """Try to detect box format from sample values."""
    if sample_boxes.shape[-1] != 4:
        return "not box coordinates"

    # Extract first valid detection
    boxes = sample_boxes.reshape(-1, 4)
    if boxes.shape[0] == 0:
        return "no sample data"

    # Look at first box
    x1, y1, x2, y2 = boxes[0]

    # Center format: cx,cy should be around center, w,h smaller
    if abs(x1 - 0.5) < 0.3 and abs(x2 - 0.5) < 0.3 and y1 < 0.5 and y2 < 0.5:
        return "center format [cx, cy, w, h]"
    # Corner format: x1,y1 close to 0, x2,y2 close to 1
    elif x1 < 0.2 and y1 < 0.2 and x2 > 0.8 and y2 > 0.8:
        return "corner format [x1, y1, x2, y2]"
    else:
        return "unclear format"


def detect_confidence_format(sample_scores: np.ndarray) -> str:
    """Detect if scores are logits or probabilities."""
    if sample_scores.size == 0:
        return "no sample data"

    scores = sample_scores.flatten()
    min_val, max_val = float(scores.min()), float(scores.max())

    # Probabilities: should be 0-1
    if 0.0 <= min_val <= 0.1 and 0.9 <= max_val <= 1.0:
        return "probabilities (0-1, use directly)"
    # Logits: usually wider range, can be negative
    elif min_val < -1.0 and max_val > 1.0:
        return "logits (need softmax)"
    else:
        return "unclear (investigate further)"


def run_sample_inference(session: ort.InferenceSession, input_name: str) -> Optional[dict]:
    """Run sample inference to analyze output value ranges."""
    try:
        # Create dummy input (adjust based on your model's expected input)
        # This assumes standard computer vision input [batch, channels, height, width]
        dummy_input = np.random.rand(1, 3, 640, 640).astype(np.float32)
        outputs = session.run(None, {input_name: dummy_input})

        analysis = {}
        for i, output in enumerate(outputs):
            output_name = session.get_outputs()[i].name
            analysis[output_name] = {
                'shape': output.shape,
                'dtype': output.dtype,
                'value_range': [float(output.min()), float(output.max())],
                'sample_values': output.flatten()[:20].tolist()  # First 20 values
            }

        return analysis
    except Exception as e:
        print(f"Warning: Sample inference failed: {e}")
        return None


def detect_model_type(outputs_analysis: dict) -> dict:
    """Try to detect the model type based on output patterns."""
    model_types = {
        'detr': {'boxes': False, 'scores': False, 'combined': False},
        'yolo': {'combined_tensor': False},
        'ssd': {'boxes': False, 'scores': False},
        'generic': True
    }

    tensor_names = list(outputs_analysis.keys())

    # DETR-style: separate boxes and scores/labels
    if any('box' in name.lower() or 'det' in name.lower() for name in tensor_names):
        if any('score' in name.lower() or 'label' in name.lower() for name in tensor_names):
            model_types['detr']['boxes'] = True
            model_types['detr']['scores'] = True

    # YOLO-style: single output tensor
    if len(tensor_names) == 1 and 'output' in tensor_names[0].lower():
        shape = outputs_analysis[tensor_names[0]]['shape']
        if len(shape) == 3:  # [batch, features, detections]
            model_types['yolo']['combined_tensor'] = True

    # Determine best match
    if model_types['detr']['boxes'] and model_types['detr']['scores']:
        return {'type': 'DETR-style', 'confidence': 'high'}
    elif model_types['yolo']['combined_tensor']:
        return {'type': 'YOLO-style', 'confidence': 'high'}
    else:
        return {'type': 'Custom/Unknown', 'confidence': 'low'}


def inspect_onnx_model(model_path: str, run_inference: bool = False):
    """Comprehensive ONNX model inspection for DeepStream integration."""

    if not Path(model_path).exists():
        print(f"❌ Error: Model file '{model_path}' not found")
        return False

    try:
        print(f"🔍 Inspecting ONNX model: {model_path}")
        print("=" * 80)

        # Load the model
        session = ort.InferenceSession(model_path)

        # Model metadata
        print("📋 MODEL METADATA:")
        meta = session.get_modelmeta()
        print(f"  Producers: {getattr(meta, 'producer_name', 'Unknown')}")
        print(f"  IR Version: {getattr(meta, 'ir_version', 'Unknown')}")
        print(f"  Opset: {getattr(meta, 'opset', 'Unknown')}")
        print()

        # Input tensors
        print("📥 INPUT TENSORS:")
        inputs = session.get_inputs()
        for i, input_info in enumerate(inputs):
            print(f"  {i+1}. Name: '{input_info.name}'")
            print(f"     Shape: {input_info.shape}")
            print(f"     Type: {input_info.type}")
        print()

        # Output tensors (main focus for custom parsers)
        print("📤 OUTPUT TENSORS (Critical for Custom Parser):")
        outputs = session.get_outputs()
        outputs_analysis = {}

        for i, output_info in enumerate(outputs):
            print(f"  {i+1}. Name: '{output_info.name}'")
            print(f"     Shape: {output_info.shape}")
            print(f"     Type: {output_info.type}")

            # Analyze shape
            shape_analysis = analyze_tensor_shape(output_info.shape, output_info.name)
            print(f"     Analysis: {shape_analysis['interpretation']}")
            print(f"     Likely format: {shape_analysis['likely_format']}")
            print(f"     Confidence: {shape_analysis['confidence']}")

            outputs_analysis[output_info.name] = shape_analysis
            print()

        # Run sample inference if requested
        inference_results = None
        if run_inference:
            print("🔬 SAMPLE INFERENCE ANALYSIS:")
            input_name = inputs[0].name if inputs else 'input'
            inference_results = run_sample_inference(session, input_name)

            if inference_results:
                for tensor_name, analysis in inference_results.items():
                    print(f"  Tensor '{tensor_name}':")
                    print(f"    Value range: [{analysis['value_range'][0]:.3f}, {analysis['value_range'][1]:.3f}]")
                    print(f"    Sample values: {analysis['sample_values'][:10]}")

                    # Try to detect coordinate system
                    if 'box' in tensor_name.lower() or outputs_analysis[tensor_name]['interpretation'] == 'bounding boxes':
                        coord_system = detect_coordinate_system(np.array(analysis['sample_values']))
                        box_format = detect_box_format(np.array(analysis['sample_values']).reshape(-1, 4)[:1])
                        print(f"    Coordinates: {coord_system['system']} ({coord_system['scaling']})")
                        print(f"    Box format: {box_format}")
                    elif 'score' in tensor_name.lower() or outputs_analysis[tensor_name]['interpretation'] == 'class probabilities/logits':
                        conf_format = detect_confidence_format(np.array(analysis['sample_values']))
                        print(f"    Confidence: {conf_format}")

                    print()
            print()

        # Model type detection
        print("🎯 DETECTED MODEL TYPE:")
        model_type = detect_model_type(outputs_analysis)
        print(f"  Type: {model_type['type']}")
        print(f"  Confidence: {model_type['confidence']}")
        print()

        # DeepStream configuration guidance
        print("⚙️  DEEPSTREAM CONFIGURATION:")
        print("1. output-blob-names (comma-separated):")
        output_names = [f"'{out.name}'" for out in outputs]
        print(f"   output-blob-names={','.join(output_names)}")

        print("\n2. parse-bbox-func-name:")
        print("   parse-bbox-func-name=deepstream_custom_bbox_parser")

        print("\n3. custom-lib-path:")
        print("   custom-lib-path=/path/to/libcustom_parser.so")

        # Try to infer number of classes
        inferred_classes = None
        for out in outputs:
            shape_analysis = analyze_tensor_shape(out.shape, out.name)
            if shape_analysis['interpretation'] == 'class probabilities/logits':
                if len(out.shape) == 2:
                    inferred_classes = out.shape[1]
                    break

        print(f"\n4. num-detected-classes:")
        if inferred_classes:
            print(f"   num-detected-classes={inferred_classes}  # Inferred from {out.name}")
        else:
            print("   num-detected-classes=YOUR_NUMBER_OF_CLASSES  # Set manually")

        print("\n5. Recommended parser configuration:")
        if model_type['type'] == 'DETR-style':
            print("   - Use focal_softmax_of_best_logit for confidence")
            print("   - Use convert_center_boxes for coordinates")
            print("   - Set BoxFormat::CENTER in Layer struct")
        elif model_type['type'] == 'YOLO-style':
            print("   - Implement custom YOLO parsing logic")
            print("   - Handle combined tensor layout")
            print("   - Extract objectness * class_prob for confidence")
        else:
            print("   - Analyze tensor layouts manually")
            print("   - Implement custom parsing logic")
            print("   - Test coordinate system and confidence format")

        print("\n💡 Next steps:")
        print("1. Copy custom_bbox_parser_template.cpp")
        print("2. Update Layer struct with tensor names and shapes")
        print("3. Implement appropriate coordinate conversion")
        print("4. Implement appropriate confidence calculation")
        print("5. Compile and test with your model")

        return True

    except Exception as e:
        print(f"❌ Error inspecting model: {e}")
        print("\n🔧 Troubleshooting:")
        print("- Ensure ONNX file is valid")
        print("- Check ONNX Runtime compatibility")
        print("- Try: pip install netron && netron your_model.onnx")
        print("- Verify model was exported correctly")
        return False


def main():
    if len(sys.argv) < 2:
        print("Usage: python inspect_onnx.py <path_to_onnx_model> [--sample-inference]")
        print("Example: python inspect_onnx.py yolov8n.onnx --sample-inference")
        sys.exit(1)

    model_path = sys.argv[1]
    run_inference = '--sample-inference' in sys.argv

    if run_inference:
        print("⚠️  Note: --sample-inference will run dummy inference to analyze value ranges")
        print("   This helps detect coordinate systems and confidence formats\n")

    success = inspect_onnx_model(model_path, run_inference)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
