# Generic DeepStream Custom Parser Template for Object Detection Models

This template provides everything needed to create a custom parser for **any object detection model** in NVIDIA DeepStream. It converts raw model outputs into the format expected by DeepStream's object detection pipeline (NvDsInferObjectDetectionInfo).

## Supported Model Types

### Object Detection Models
- **Transformer-based**: DETR, RT-DETR, DINO, FocalNet, RFDETR, Deformable DETR
- **CNN-based**: YOLOv5/v7/v8/v9, YOLO-NAS, YOLOR, PP-YOLOE
- **Two-stage**: Faster R-CNN, Cascade R-CNN, Mask R-CNN
- **Single-stage**: SSD, RetinaNet, FCOS
- **Anchor-free**: CenterNet, CornerNet, YOLOX
- **Custom architectures**: Any model with bounding box outputs

### Other Supported Model Types (Different Parser Interface)
- **Instance Segmentation**: Mask R-CNN, YOLACT, SOLO (requires additional mask parsing)
- **Pose Estimation**: OpenPose, HRNet, AlphaPose (requires keypoint parsing)
- **Classification**: Standard classifiers (uses different parser interface)
- **Multi-task**: Models doing detection + classification simultaneously

## Quick Start for Any Detection Model

1. **Inspect your ONNX model:**
   ```bash
   python inspect_onnx.py path/to/your_model.onnx
   ```

2. **Analyze the output and determine your model type:**
   - Look at tensor shapes and names
   - Identify coordinate format and confidence representation
   - Choose appropriate parsing strategy

3. **Copy and adapt the template:**
   ```bash
   cp custom_bbox_parser_template.cpp my_model_parser.cpp
   # Edit my_model_parser.cpp with your model's specifications
   ```

4. **Configure DeepStream:**
   ```bash
   cp config_template.txt my_model_config.txt
   # Edit my_model_config.txt with values from inspection
   ```

5. **Compile and test:**
   ```bash
   make clean && make
   ./test_parser.sh libmy_model_parser.so
   ```

## Understanding DeepStream Custom Parsers

### What is a Custom Parser?

DeepStream's `nvinfer` plugin runs inference on your model, but the raw outputs (tensors) need to be converted into a standard format that DeepStream understands. This conversion is done by a **custom parser** - a C++ function that:

1. Receives raw tensor outputs from your model
2. Applies model-specific logic (softmax, thresholding, coordinate conversion)
3. Returns `NvDsInferObjectDetectionInfo` objects that DeepStream can use

### When Do You Need a Custom Parser?

You need a custom parser when your model outputs **don't match DeepStream's built-in parsers**:

- **Built-in parsers work for:**
  - YOLO models (various versions)
  - SSD models
  - Faster R-CNN models

- **Custom parser needed for:**
  - DETR-based models (like RT-DETR, FocalNet)
  - Custom architectures
  - Non-standard output formats
  - Special post-processing requirements
  - Models not following standard conventions

## Generic Step-by-Step Guide for Any Detection Model

### Step 1: Comprehensive Model Inspection

First, understand your model's inputs and outputs completely:

```bash
python inspect_onnx.py path/to/your_model.onnx
```

**What to look for in the output:**

1. **Output Tensor Names and Shapes**:
   ```
   OUTPUT TENSORS (Configure these in your custom parser):
     1. Name: 'output' or 'boxes' or 'dets'
        Shape: [batch, detections, features] or [batch, features, detections]
        Type: tensor(float)
   ```

2. **Tensor Structure Analysis**:
   - **2D Tensors [batch, classes]**: Usually class probabilities/logits
   - **2D Tensors [batch, boxes]**: Usually box coordinates
   - **3D Tensors [batch, features, detections]**: Complex layouts (YOLO-style)
   - **4D Tensors**: Usually feature maps (need additional processing)

3. **Common Patterns**:
   - **DETR-style**: `boxes` [N,4] + `labels` [N,C] + `scores` [N,C]
   - **YOLO-style**: `output` [1, (4+C+1)*anchors, grid_h, grid_w] or flattened
   - **SSD-style**: `boxes` [N,4] + `scores` [N,C]
   - **Custom**: Various combinations

### Step 2: Identify Your Model's Output Format

Use this systematic approach to understand your model's outputs:

#### A. Examine Tensor Dimensions and Interpret Layout

**For each output tensor, ask:**
1. What does each dimension represent?
2. Are coordinates normalized (0-1) or absolute pixels?
3. Are scores logits (need softmax) or probabilities (direct use)?
4. What's the box coordinate format?

**Common Dimension Patterns:**

| Shape | Likely Meaning | Examples |
|-------|---------------|----------|
| [1, 4, N] | N boxes with [x,y,w,h] each | DETR, CenterNet |
| [1, N, 4] | N boxes with [x,y,w,h] each | DETR variants |
| [1, 4+C, N] | N detections with [x,y,w,h,scores...] | YOLO |
| [1, N, C] | N detections with C class scores | SSD, DETR |
| [1, C, N] | N detections with C class scores | Some DETR variants |

#### B. Test with Sample Inference (Optional but Recommended)

```python
import onnxruntime as ort
import numpy as np

# Load model
session = ort.InferenceSession('your_model.onnx')

# Create dummy input (adjust shape for your model)
dummy_input = np.random.rand(1, 3, 640, 640).astype(np.float32)

# Run inference
outputs = session.run(None, {'input': dummy_input})

# Examine output ranges and patterns
for i, output in enumerate(outputs):
    print(f"Output {i}: shape={output.shape}, range=[{output.min():.3f}, {output.max():.3f}]")
    print(f"Sample values: {output.flatten()[:10]}")
```

This helps you understand:
- Value ranges (normalized coordinates are usually 0-1)
- Score magnitudes (logits are often -10 to +10, probabilities 0-1)
- Data patterns

#### C. Identify Coordinate System

**Check if coordinates are:**
- **Normalized (0-1)**: Values typically 0.0-1.0, need scaling by image dimensions
- **Absolute pixels**: Values can be 0 to image_size, no scaling needed

**Box Format Detection:**
- **Center [cx,cy,w,h]**: cx,cy usually in middle of image range
- **Corner [x1,y1,x2,y2]**: x1,y1 close to 0, x2,y2 closer to 1.0 or image_size
- **YOLO special**: May include additional objectness scores

### Step 3: Choose the Appropriate Parsing Strategy

Based on your analysis, select the right approach:

#### DETR-Style Models (Separate boxes and scores)
```cpp
// Features: Separate tensors for boxes and class scores
// Use: focal_softmax_of_best_logit + convert_center_boxes
struct Layer {
  struct Boxes { static constexpr std::string_view NAME = "boxes"; };
  struct Scores { static constexpr std::string_view NAME = "scores"; };
};
```

#### YOLO-Style Models (Single combined tensor)
```cpp
// Features: All data in one tensor [batch, features, detections]
// Use: Custom parsing logic to extract boxes and scores
struct Layer {
  struct Combined { static constexpr std::string_view NAME = "output"; };
};
```

#### SSD-Style Models (Boxes + Scores separate)
```cpp
// Features: Separate boxes and class scores
// Use: standard_softmax + convert_corner_boxes
struct Layer {
  struct Boxes { static constexpr std::string_view NAME = "boxes"; };
  struct Scores { static constexpr std::string_view NAME = "scores"; };
};
```

#### Custom Models
```cpp
// Features: Whatever your model outputs
// Use: Implement custom parsing logic
struct Layer {
  struct Custom { static constexpr std::string_view NAME = "your_tensor"; };
};
```

### Step 3: Configure the Layer Structure

Update the `Layer` struct in `custom_bbox_parser_template.cpp` based on your model analysis:

```cpp
struct Layer {
  // Example configurations for different model types:

  // DETR-style (separate boxes and scores)
  struct Boxes {
    static constexpr std::string_view NAME = "boxes";  // From inspect_onnx.py
    static constexpr NvDsInferDataType TYPE = FLOAT;
    enum Dims { DETECTIONS=0, BOXES=1, NUM_DIMS=2 };
    enum BoxFormat { CENTER, CORNER };
    static constexpr BoxFormat FORMAT = CENTER;  // Based on your analysis
    enum Box { CX, CY, W, H, SIZE };  // For center format
  };
  struct Scores {
    static constexpr std::string_view NAME = "scores";
    static constexpr NvDsInferDataType TYPE = FLOAT;
    enum Dims { DETECTIONS=0, CLASSES=1, NUM_DIMS=2 };
    static constexpr unsigned int BACKGROUND = 0;
  };

  // YOLO-style (single combined tensor)
  // struct Combined {
  //   static constexpr std::string_view NAME = "output";
  //   static constexpr NvDsInferDataType TYPE = FLOAT;
  //   enum Dims { BATCH=0, FEATURES=1, DETECTIONS=2, NUM_DIMS=3 };
  // };

  // SSD-style (separate boxes and scores)
  // struct Boxes { /* corner format */ };
  // struct Scores { /* direct probabilities */ };
};
```

### Step 4: Implement Coordinate System Conversion

Based on your coordinate analysis, implement the appropriate conversion:

```cpp
// For CENTER format [cx, cy, w, h] normalized 0-1
template <typename T>
auto convert_center_boxes(std::span<const T, 4> boxes, int width, int height)
    -> std::array<float, 4> {
  float cx = boxes[0] * width;   // Center X
  float cy = boxes[1] * height;  // Center Y
  float w = boxes[2] * width;    // Width
  float h = boxes[3] * height;   // Height

  return {
    cx - w/2,  // x1 = center_x - width/2
    cy - h/2,  // y1 = center_y - height/2
    cx + w/2,  // x2 = center_x + width/2
    cy + h/2   // y2 = center_y + height/2
  };
}

// For CORNER format [x1, y1, x2, y2] normalized 0-1
template <typename T>
auto convert_corner_boxes(std::span<const T, 4> boxes, int width, int height)
    -> std::array<float, 4> {
  return {
    boxes[0] * width,   // x1
    boxes[1] * height,  // y1
    boxes[2] * width,   // x2
    boxes[3] * height   // y2
  };
}

// For ABSOLUTE coordinates (already in pixels)
template <typename T>
auto convert_absolute_boxes(std::span<const T, 4> boxes, int width, int height)
    -> std::array<float, 4> {
  return {boxes[0], boxes[1], boxes[2], boxes[3]};  // No scaling
}
```

### Step 5: Implement Confidence Score Calculation

Choose based on whether your model outputs logits or probabilities:

```cpp
// For LOGITS (need softmax normalization)
auto best = standard_softmax(class_logits);  // For most models
// auto best = focal_softmax_of_best_logit(class_logits, thresholds);  // For DETR

// For PROBABILITIES (already normalized)
auto best = std::make_pair(
  argmax(class_probs),  // Class with highest probability
  class_probs[argmax(class_probs)]  // The probability value
);

// For YOLO-style (objectness * class probability)
float objectness = detection[4];  // Usually index 4 in YOLO
auto class_probs = std::span(&detection[5], num_classes);
float max_class_prob = *std::max_element(class_probs.begin(), class_probs.end());
auto best = std::make_pair(argmax(class_probs), objectness * max_class_prob);
```

### Step 6: Configure DeepStream for Your Model

Modify `config_template.txt` with values from your model inspection:

```ini
[property]
# Model basics
num-detected-classes=80                    # From your dataset (including background if used)
onnx-file=models/your_model.onnx           # Path to your ONNX model

# Custom parser settings
parse-bbox-func-name=deepstream_your_model_bbox    # Your function name
custom-lib-path=/path/to/libyour_model_parser.so   # Compiled library path
output-blob-names=boxes,scores             # From inspect_onnx.py (comma-separated)

# Inference settings
batch-size=1                               # Usually 1 for detection models
input-tensor-from-meta=0                   # Use network input dimensions

# Performance tuning
gie-unique-id=1
network-mode=0                             # 0=FP32, 1=FP16, 2=INT8
workspace-size=1000000000                  # 1GB, increase for large models

# Detection parameters
network-type=0                             # 0 = Detector
classifier-threshold=0.5                   # Minimum confidence for display
maintain-aspect-ratio=1                    # Keep aspect ratio during resize
cluster-mode=4                             # 4 = NMS (Non-Maximum Suppression)

# Per-class thresholds (optional, for fine-tuning)
[class-attrs-all]
pre-cluster-threshold=0.4                  # Threshold before NMS
```

### Step 7: Compile and Test Your Parser

#### Compilation
```bash
# Use the provided Makefile (recommended)
make clean && make

# Or compile manually
g++ -std=c++20 -fPIC -shared \
    -I/opt/nvidia/deepstream/deepstream/sources/includes \
    -I/usr/local/cuda/include \
    -lnvdsinfer_custom_impl \
    -L/opt/nvidia/deepstream/deepstream/lib \
    my_model_parser.cpp \
    -o libmy_model_parser.so
```

#### Validation Testing
```bash
# Test the compiled library
./test_parser.sh libmy_model_parser.so

# Should output:
# ✓ Library file exists
# ✓ Library is a valid shared object
# ✓ Required function found
```

### Step 8: Test with DeepStream Pipeline

Start with a simple test pipeline:

```bash
# Test with video file
gst-launch-1.0 filesrc location=test_video.mp4 ! \
    qtdemux name=demux demux.video_0 ! queue ! h264parse ! nvv4l2decoder ! \
    nvvideoconvert ! "video/x-raw(memory:NVMM),width=640,height=640" ! \
    mux.sink_0 nvstreammux name=mux width=640 height=640 batch-size=1 ! \
    nvinfer config-file-path=my_model_config.txt ! \
    nvdsosd ! nvvideoconvert ! "video/x-raw(memory:NVMM),format=NV12" ! \
    nvv4l2h264enc ! h264parse ! mp4mux ! filesink location=output.mp4

# Test with RTSP stream (replace with your stream)
gst-launch-1.0 rtspsrc location="rtsp://your-stream" ! \
    rtph264depay ! h264parse ! nvv4l2decoder ! \
    nvvideoconvert ! "video/x-raw(memory:NVMM),width=640,height=640" ! \
    nvinfer config-file-path=my_model_config.txt ! \
    nvdsosd ! nvvideoconvert ! "video/x-raw(memory:NVMM),format=NV12" ! \
    nvv4l2h264enc ! h264parse ! mp4mux ! filesink location=output.mp4
```

### Step 9: Debug and Validate Results

#### Enable Debug Logging
```bash
# Add to your gst-launch command for verbose output
GST_DEBUG=3,nvinfer:5 gst-launch-1.0 ...
```

#### Common Validation Checks
1. **Parser gets called**: Look for your function name in debug logs
2. **Tensors found**: Verify output-blob-names match model outputs
3. **Dimensions correct**: Check tensor shapes match your Layer struct
4. **Boxes visible**: Detections should appear as bounding boxes on video
5. **Coordinates valid**: Boxes should be within frame boundaries

## Important Caveats and Validation Steps

### Coordinate System Caveats

1. **Normalization Detection**:
   - **Normalized (0-1)**: Most common, requires scaling by image dimensions
   - **Absolute pixels**: Rare, no scaling needed but check max values
   - **Test**: Run inference on sample image, check if coordinates exceed 1.0

2. **Box Format Detection**:
   - **Center format**: cx,cy values cluster around 0.5, w,h < 1.0
   - **Corner format**: x1,y1 close to 0, x2,y2 close to 1.0
   - **YOLO format**: May include objectness scores and multiple classes

3. **Origin Point**:
   - Most models use top-left (0,0) as origin
   - Some use center of image - check your model's documentation

### Confidence Score Validation

1. **Logits vs Probabilities**:
   - **Logits**: Usually range -10 to +10, need softmax
   - **Probabilities**: Range 0-1, use directly
   - **Detection**: Run sample inference, check value ranges

2. **Background Class Handling**:
   - Usually class 0, but verify with model documentation
   - Some models don't have explicit background class

### Tensor Layout Validation

1. **Dimension Order**:
   - `[batch, detections, features]` vs `[batch, features, detections]`
   - Check actual values, not just shapes

2. **Memory Layout**:
   - Row-major (C-style) vs column-major
   - Usually contiguous in memory

### Performance Considerations

1. **Early Filtering**: Use thresholds to avoid processing invalid detections
2. **Numerical Stability**: Use `long double` for softmax calculations
3. **Memory Access**: Prefer contiguous memory access patterns

## Common Issues and Solutions

### Model Inspection Issues
- **"Model file not found"**: Check path and permissions
- **"No outputs found"**: Model might be corrupted, try re-exporting
- **"Dynamic shapes"**: Some models have variable dimensions

### Parser Compilation Issues
- **Missing headers**: Verify DeepStream installation path
- **Linker errors**: Check library paths and dependencies
- **Architecture mismatch**: Ensure cross-compilation settings

### Runtime Issues
- **"Unable to find output layers"**:
  - Verify `output-blob-names` exactly match ONNX tensor names
  - Run `inspect_onnx.py` to confirm tensor names
  - Check for typos (case-sensitive)

- **"Layer dimension mismatch"**:
  - Compare your `Layer::Dims` with actual tensor shapes
  - Dynamic batch size might change dimensions
  - Some models reshape tensors during inference

- **Incorrect/Invisible bounding boxes**:
  - Verify coordinate conversion (center vs corner)
  - Check normalization (0-1 vs pixel coordinates)
  - Ensure clamping doesn't remove valid boxes
  - Test with known-good detections

- **No detections found**:
  - Lower `classifier-threshold` in config
  - Check confidence calculation logic
  - Verify softmax implementation
  - Test with higher `pre-cluster-threshold`

- **Performance issues**:
  - Add early filtering to avoid processing invalid detections
  - Profile tensor access patterns
  - Consider model optimization (FP16, TensorRT)

## Advanced Topics

### Handling Multiple Output Tensors

Some models have complex outputs. Extend the template:

```cpp
struct Layer {
  struct Boxes { /* ... */ };
  struct Scores { /* ... */ };
  struct Masks { /* ... */ };  // For instance segmentation
};
```

### Custom Confidence Calculations

For specialized models, implement your own confidence function:

```cpp
template <typename T>
auto custom_confidence_calc(std::span<const T> outputs)
    -> std::optional<std::pair<std::size_t, T>> {
  // Your custom logic here
}
```

### Coordinate System Handling

For models with different coordinate systems:

```cpp
// Example: YOLO format [x,y,w,h,conf,class1,class2,...]
auto [class_id, confidence] = parse_yolo_detection(detection_tensor);
auto [x1,y1,x2,y2] = convert_yolo_boxes(detection_tensor, width, height);
```

## File Structure

```
template_bbox/
├── custom_bbox_parser_template.cpp  # Main template - copy and modify
├── config_template.txt              # DeepStream config template
├── inspect_onnx.py                  # Model inspection script
└── README.md                        # This file
```

## Getting Help

1. **Check the comments** in the template files - they explain each section
2. **Run the inspection script** to understand your model
3. **Start simple** - get basic detection working before optimizing
4. **Compare with working examples** like the RFDETR implementation
5. **Use DeepStream debugging** - enable verbose logging to see parser errors

The template is designed to be comprehensive yet modular. Start with the basic structure, then add complexity as needed for your specific model.
