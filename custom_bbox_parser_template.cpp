/*
 * Template for Custom Bounding Box Parser in NVIDIA DeepStream
 *
 * This template shows how to create a custom parsing function for any object detection model
 * in NVIDIA DeepStream. It converts raw model outputs into the format expected by DeepStream's
 * object detection pipeline (NvDsInferObjectDetectionInfo).
 *
 * INSTRUCTIONS FOR USE:
 * 1. Copy this file and rename it for your model
 * 2. Run: python inspect_onnx.py your_model.onnx --sample-inference
 * 3. Update Layer struct with tensor names and formats from inspection
 * 4. Choose appropriate confidence calculation (softmax type)
 * 5. Choose appropriate box coordinate conversion
 * 6. Update config_template.txt with your model's specifications
 * 7. Compile and test with DeepStream pipeline
 *
 * SUPPORTED MODEL TYPES:
 * - DETR-based: DETR, RT-DETR, FocalNet, RFDETR (focal softmax)
 * - YOLO-based: YOLOv5/8/9, YOLO-NAS (custom parsing)
 * - SSD-based: SSD, RetinaNet, Faster R-CNN (standard softmax)
 * - Custom architectures with bounding box outputs
 *
 * REQUIRED TOOLS:
 * - onnxruntime: pip install onnxruntime
 * - Run inspect_onnx.py for comprehensive model analysis
 */

// ============================================================================
// REQUIRED HEADERS - DO NOT MODIFY
// ============================================================================

// NVIDIA DeepStream inference headers - required for custom parser interface
#include <nvdsinfer.h>              // Core DeepStream inference types
#include <nvdsinfer_custom_impl.h>  // Custom parser implementation interface

// Standard C++ libraries for tensor operations and data structures
#include <algorithm>    // std::find_if, std::clamp, std::max
#include <cassert>      // assert() for debugging
#include <cmath>        // std::exp, std::log
#include <cstddef>      // std::size_t
#include <cstdint>      // Fixed-width integer types
#include <iostream>     // std::cerr for error messages
#include <limits>       // std::numeric_limits
#include <optional>     // std::optional for safe returns
#include <span>         // std::span for safe buffer access (C++20)
#include <string_view>  // std::string_view for efficient string handling
#include <utility>      // std::pair, std::make_pair
#include <vector>       // std::vector for dynamic arrays

namespace {
// Anonymous namespace to keep all functions and types private to this translation unit

// ============================================================================
// MODEL-SPECIFIC CONFIGURATION - MODIFY THESE FOR YOUR MODEL
// ============================================================================

/*
 * STEP 1: Inspect your ONNX model to determine output tensor names and shapes
 *
 * Use one of these methods:
 *
 * Method A - Netron (Visual):
 *   pip install netron
 *   netron your_model.onnx
 *   Look for output nodes and their names/shapes
 *
 * Method B - Python script (see inspect_onnx.py):
 *   python inspect_onnx.py your_model.onnx
 *
 * Method C - ONNX Runtime:
 *   import onnxruntime as ort
 *   session = ort.InferenceSession('your_model.onnx')
 *   for output in session.get_outputs():
 *       print(f"Name: {output.name}, Shape: {output.shape}, Type: {output.type}")
 *
 * Expected output format examples:
 * - YOLO: "output" or "boxes", "scores" (single tensor with boxes + scores)
 * - SSD: "boxes", "scores"
 * - Faster R-CNN: "boxes", "scores", "labels"
 * - DETR/RFDETR: "dets", "labels" (this template is based on DETR-style)
 */

// ============================================================================
// MODEL-SPECIFIC LAYER CONFIGURATION - MODIFY FOR YOUR MODEL
// ============================================================================

/*
 * This struct defines the exact structure of your model's output tensors.
 * You must inspect your ONNX model and update these values to match.
 *
 * HOW TO DETERMINE THESE VALUES:
 * 1. Run: python inspect_onnx.py your_model.onnx
 * 2. Look at "OUTPUT TENSORS" section
 * 3. Update tensor names, dimensions, and data types accordingly
 *
 * The Layer struct serves as a compile-time configuration for your parser.
 * All the magic numbers and names specific to your model are defined here.
 */

// Model-specific output layer configuration - UPDATE FOR YOUR MODEL
//
// This struct defines the exact structure of your model's output tensors.
// Update these values based on inspect_onnx.py output.
//
// COMMON PATTERNS:
//
// DETR-style (DETR, RT-DETR, FocalNet):
// - Separate "boxes" [N,4] and "scores/labels" [N,C] tensors
// - Center format coordinates, focal softmax confidence
//
// YOLO-style (YOLOv5/8/9):
// - Single "output" tensor [1, (5+C)*anchors, grid_h, grid_w]
// - Center format, objectness * class probability confidence
//
// SSD-style (SSD, RetinaNet):
// - Separate "boxes" [N,4] and "scores" [N,C] tensors
// - Corner format coordinates, standard softmax confidence

struct Layer {
  // ============================================================================
  // PRIMARY OUTPUT TENSORS - CONFIGURE BASED ON YOUR MODEL TYPE
  // ============================================================================

  struct Boxes {
    // Exact tensor name from your ONNX model (from inspect_onnx.py "OUTPUT TENSORS")
    static constexpr std::string_view NAME = "YOUR_BOXES_TENSOR";  // CHANGE THIS!
    static constexpr NvDsInferDataType TYPE = FLOAT;

    // Tensor dimensions - must match your model's actual output shape
    enum Dims : std::uint8_t {
      DETECTIONS = 0,  // Usually contains number of detections
      BOXES = 1,       // Usually contains [x,y,w,h] or [x1,y1,x2,y2]
      NUM_DIMS = 2,    // 2D tensors are most common
    };

    // Coordinate format used by your model (critical for correct parsing!)
    enum BoxFormat {
      CENTER,  // [center_x, center_y, width, height] - DETR, YOLO
      CORNER,  // [x1, y1, x2, y2] - SSD, Faster R-CNN
      YOLO     // Special YOLO format (handled differently)
    };
    static constexpr BoxFormat FORMAT = CENTER;  // CHANGE based on inspect_onnx.py!

    // Box parameter indices - depends on FORMAT above
    // For CENTER format use: { CX, CY, W, H, SIZE }
    // For CORNER format use: { X1, Y1, X2, Y2, SIZE }
    enum Box : std::uint8_t {
      CX, CY, W, H, SIZE  // Currently configured for CENTER format
    };
  };

  struct Classes {
    // Exact tensor name for class scores/probabilities/logits
    static constexpr std::string_view NAME = "YOUR_SCORES_TENSOR";  // CHANGE THIS!
    static constexpr NvDsInferDataType TYPE = FLOAT;

    enum Dims : std::uint8_t {
      DETECTIONS = 0,  // Number of detections (must match Boxes::DETECTIONS)
      CLASSES = 1,     // Number of classes (including background)
      NUM_DIMS = 2,    // Usually 2 dimensions
    };

    // Background class index - verify with your model's documentation
    // Usually 0, but some models use different indexing
    static constexpr unsigned int BACKGROUND = 0;
  };

  // ============================================================================
  // OPTIONAL: FOR COMPLEX MODEL ARCHITECTURES
  // ============================================================================

  // Uncomment and modify for models with additional outputs (masks, keypoints, etc.)
  // struct Masks {
  //   static constexpr std::string_view NAME = "masks";
  //   static constexpr NvDsInferDataType TYPE = FLOAT;
  //   // Add dimensions and processing for instance segmentation
  // };

  // For YOLO models with single combined tensor (uncomment and modify):
  // struct Combined {
  //   static constexpr std::string_view NAME = "output";
  //   static constexpr NvDsInferDataType TYPE = FLOAT;
  //   enum Dims { BATCH=0, FEATURES=1, DETECTIONS=2, NUM_DIMS=3 };
  //   // Requires custom parsing logic in main function
  // };
};

// ============================================================================
// CONFIDENCE CALCULATION FUNCTIONS - CHOOSE BASED ON YOUR MODEL TYPE
// ============================================================================

/*
 * CHOOSING THE RIGHT CONFIDENCE CALCULATION:
 *
 * 1. DETR-style models (DETR, RT-DETR, FocalNet):
 *    - Use focal_softmax_of_best_logit (efficient, handles focal loss)
 *    - Models output logits, need threshold-based filtering
 *
 * 2. Traditional classification models (SSD, RetinaNet, Faster R-CNN):
 *    - Use standard_softmax (standard normalization)
 *    - Models output logits or direct probabilities
 *
 * 3. YOLO-style models:
 *    - Custom logic: objectness * max_class_probability
 *    - Models have separate objectness and class scores
 *
 * 4. Models with direct probabilities:
 *    - No softmax needed, use values directly
 *    - Check if values are already 0-1 probabilities
 *
 * Use inspect_onnx.py --sample-inference to check value ranges!
 */

// ============================================================================
// CONFIDENCE CALCULATION FUNCTIONS - CHOOSE BASED ON YOUR MODEL TYPE
// ============================================================================

/*
 * STANDARD SOFTMAX - For traditional classification models (SSD, Faster R-CNN, etc.)
 *
 * This function computes the standard softmax probability for the most likely class.
 * Use this for models that output raw classification logits.
 *
 * Parameters:
 *   logits: Array of class logits/scores from the model [class0, class1, ..., classN]
 *
 * Returns:
 *   pair<class_id, confidence> if detection is valid (not background)
 *   nullopt if background class is most likely (filtered out)
 */
template <typename T>
auto standard_softmax(std::span<const T> logits)
    -> std::optional<std::pair<std::size_t, T>> {
  // Step 1: Find the class with highest logit value (argmax)
  std::size_t max_idx = 0;
  T max_val = logits[0];
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > max_val) {
      max_val = logits[i];
      max_idx = i;
    }
  }

  // Step 2: Filter out background detections
  // Most models use class 0 as background, but check your model's convention
  if (max_idx == Layer::Classes::BACKGROUND) {
    return std::nullopt;  // Skip this detection
  }

  // Step 3: Compute softmax probability for the best class
  // softmax(z_i) = exp(z_i) / sum(exp(z_j) for all j)
  // Using log-sum-exp trick for numerical stability: exp(z_i - z_max) / sum(exp(z_j - z_max))
  long double sum_exp = 0.0L;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    sum_exp += std::exp(static_cast<long double>(logits[i] - max_val));
  }
  const long double p_max = 1.0L / sum_exp;
  const T confidence = static_cast<T>(p_max);

  return std::make_pair(max_idx, confidence);
}

/*
 * FOCAL LOSS SOFTMAX - For DETR-based models (DETR, RT-DETR, RFDETR, etc.)
 *
 * This implements the focal loss approach used in DETR models where:
 * 1. We use per-class confidence thresholds for early rejection
 * 2. Compute softmax only for the best class efficiently
 * 3. Skip detections that would be below threshold even with perfect softmax
 *
 * This is more efficient than standard softmax and matches DETR's training objective.
 *
 * Parameters:
 *   logits: Class logits from the model [class0, class1, ..., classN]
 *   thresholds: Per-class confidence thresholds from DeepStream config
 *
 * Returns:
 *   pair<class_id, confidence> if detection passes threshold test
 *   nullopt if detection would be below threshold (early rejection)
 */
template <typename T>
auto focal_softmax_of_best_logit(std::span<const T> logits,
                               std::span<const T> thresholds)
    -> std::optional<std::pair<std::size_t, T>> {
  const std::size_t size = logits.size();
  assert(size > 0 && "Logits array cannot be empty");
  assert(thresholds.size() == size && "Thresholds must match number of classes");

  // Step 1: Find the class with highest logit (same as standard argmax)
  std::size_t max_idx = 0;
  T max_val = logits[0];
  for (std::size_t i = 1; i < size; ++i) {
    if (logits[i] > max_val) {
      max_val = logits[i];
      max_idx = i;
    }
  }

  // Step 2: Filter background class detections
  if (max_idx == Layer::Classes::BACKGROUND) {
    return std::nullopt;
  }

  // Step 3: Get threshold for this class and compute early rejection limit
  // The threshold comes from DeepStream config (perClassPreclusterThreshold)
  T threshold = thresholds[max_idx];

  // Convert threshold to a limit for early rejection
  // If sum of exp(other_logits - max_logit) exceeds this limit,
  // then the final softmax probability will be < threshold
  const long double eps = std::numeric_limits<long double>::epsilon();
  const long double thr = std::max(static_cast<long double>(threshold), eps);
  const long double limit = 1.0L / thr - 1.0L;

  // Step 4: Accumulate exp scores for all other classes
  // This is the key optimization: we can reject detections early
  long double sum_exp_others = 0.0L;
  for (std::size_t i = 0; i < size; ++i) {
    if (i == max_idx) continue;  // Skip the max class itself

    const auto diff = static_cast<long double>(logits[i] - max_val);
    sum_exp_others += std::exp(diff);

    // Early rejection: if sum already exceeds limit, probability too low
    if (sum_exp_others > limit) {
      return std::nullopt;
    }
  }

  // Step 5: Compute exact softmax probability for the max logit
  // p_max = exp(max_logit) / sum(exp(all_logits))
  //       = 1 / (1 + sum(exp(other_logits - max_logit)))
  const long double p_max_ld = 1.0L / (1.0L + sum_exp_others);
  const T confidence = static_cast<T>(p_max_ld);

  return std::make_pair(max_idx, confidence);
}

// ============================================================================
// BOX COORDINATE CONVERSION - MODIFY FOR YOUR MODEL'S FORMAT
// ============================================================================

/*
 * STEP 3: Implement box coordinate conversion for your model's format
 *
 * Common formats and conversions needed:
 *
 * 1. CENTER format [cx, cy, w, h] - normalized (0-1):
 *    x1 = (cx - w/2) * width
 *    y1 = (cy - h/2) * height
 *    x2 = x1 + w * width
 *    y2 = y1 + h * height
 *
 * 2. CORNER format [x1, y1, x2, y2] - normalized (0-1):
 *    x1 = x1 * width
 *    y1 = y1 * height
 *    x2 = x2 * width
 *    y2 = y2 * height
 *
 * 3. ABSOLUTE coordinates (pixels):
 *    No scaling needed, just clamp to image boundaries
 */

// ============================================================================
// BOX COORDINATE CONVERSION FUNCTIONS - CHOOSE BASED ON YOUR MODEL'S FORMAT
// ============================================================================

/*
 * CENTER FORMAT CONVERSION - For models like DETR, RFDETR, YOLO, etc.
 *
 * Converts from center-based coordinates to corner coordinates.
 * Input:  [center_x, center_y, width, height] - normalized (0-1)
 * Output: [x1, y1, x2, y2] - pixel coordinates
 *
 * Formula:
 *   x1 = (cx - w/2) * image_width
 *   y1 = (cy - h/2) * image_height
 *   x2 = x1 + w * image_width
 *   y2 = y1 + h * image_height
 */
template <typename T>
auto convert_center_boxes(std::span<const T, Layer::Boxes::SIZE> boxes,
                         unsigned int width, unsigned int height)
    -> std::array<float, 4> {  // Returns [x1, y1, x2, y2] in pixels
  // Extract normalized center coordinates from model output
  const T cx = boxes[0];  // Center X (0-1)
  const T cy = boxes[1];  // Center Y (0-1)
  const T w = boxes[2];   // Width (0-1)
  const T h = boxes[3];   // Height (0-1)

  // Convert from normalized center format to pixel corner format
  float x1 = (cx - w/2) * width;   // Top-left X
  float y1 = (cy - h/2) * height;  // Top-left Y
  float x2 = x1 + w * width;       // Bottom-right X
  float y2 = y1 + h * height;      // Bottom-right Y

  // Clamp coordinates to image boundaries to prevent out-of-bounds access
  const float max_x = width - 1.0f;
  const float max_y = height - 1.0f;
  x1 = std::clamp(x1, 0.0f, max_x);
  y1 = std::clamp(y1, 0.0f, max_y);
  x2 = std::clamp(x2, 0.0f, max_x);
  y2 = std::clamp(y2, 0.0f, max_y);

  return {x1, y1, x2, y2};
}

/*
 * CORNER FORMAT CONVERSION - For models like SSD, Faster R-CNN, etc.
 *
 * Converts from corner coordinates to corner coordinates (simple scaling).
 * Input:  [x1, y1, x2, y2] - normalized (0-1)
 * Output: [x1, y1, x2, y2] - pixel coordinates
 *
 * Formula:
 *   x1_pixel = x1_normalized * image_width
 *   y1_pixel = y1_normalized * image_height
 *   x2_pixel = x2_normalized * image_width
 *   y2_pixel = y2_normalized * image_height
 */
template <typename T>
auto convert_corner_boxes(std::span<const T, Layer::Boxes::SIZE> boxes,
                         unsigned int width, unsigned int height)
    -> std::array<float, 4> {  // Returns [x1, y1, x2, y2] in pixels
  // Extract normalized corner coordinates from model output
  const T x1_norm = boxes[0];  // Top-left X (0-1)
  const T y1_norm = boxes[1];  // Top-left Y (0-1)
  const T x2_norm = boxes[2];  // Bottom-right X (0-1)
  const T y2_norm = boxes[3];  // Bottom-right Y (0-1)

  // Scale normalized coordinates to pixel coordinates
  float x1 = x1_norm * width;
  float y1 = y1_norm * height;
  float x2 = x2_norm * width;
  float y2 = y2_norm * height;

  // Clamp coordinates to image boundaries
  const float max_x = width - 1.0f;
  const float max_y = height - 1.0f;
  x1 = std::clamp(x1, 0.0f, max_x);
  y1 = std::clamp(y1, 0.0f, max_y);
  x2 = std::clamp(x2, 0.0f, max_x);
  y2 = std::clamp(y2, 0.0f, max_y);

  return {x1, y1, x2, y2};
}

// ============================================================================
// GENERIC UTILITIES (usually don't need modification)
// ============================================================================

// ============================================================================
// GENERIC DEEPSTREAM UTILITIES - DO NOT MODIFY (unless adding new formats)
// ============================================================================

/*
 * FIND LAYER BY NAME AND TYPE
 *
 * Searches through all output layers from the model to find the one matching
 * the specified name and data type. This is a standard DeepStream pattern.
 *
 * Parameters:
 *   layers: All output layers from the inference engine
 *   name: Exact tensor name from your model (must match ONNX output names)
 *   type: Data type (usually FLOAT for neural network outputs)
 *
 * Returns:
 *   Layer info if found, nullopt if not found (usually indicates model mismatch)
 */
auto find_layer(const std::vector<NvDsInferLayerInfo> &layers,
                const std::string_view &name,
                NvDsInferDataType type) -> std::optional<NvDsInferLayerInfo> {
  // Lambda function to check if layer matches our criteria
  auto name_and_type_match = [&](auto const &layer) -> bool {
    return layer.dataType == type && layer.layerName == name;
  };

  // Find first layer that matches both name and type
  auto ilayer = std::find_if(layers.begin(), layers.end(), name_and_type_match);
  if (ilayer == layers.end()) return std::nullopt;

  return *ilayer;
}

/*
 * EXTRACT SUB-VIEW FROM FLAT TENSOR
 *
 * Tensors are stored as flat 1D arrays, but we need to access individual
 * detections. This function extracts a slice for one detection.
 *
 * For example, if tensor shape is [100, 4] for boxes:
 * - offset=0, size=4 → boxes for detection 0
 * - offset=1, size=4 → boxes for detection 1
 * - etc.
 *
 * Parameters:
 *   buffer: Flat tensor buffer
 *   offset: Which detection to extract (0-based index)
 *   size: Number of elements per detection
 *
 * Returns:
 *   Span pointing to the requested detection's data
 */
template <typename T>
auto view(std::span<const T> buffer, unsigned int offset, unsigned int size)
    -> std::span<const T> {
  // Calculate starting position in flat buffer
  const auto block_start = static_cast<std::size_t>(offset) * size;
  const auto block_size = static_cast<std::size_t>(size);

  // Safety check: ensure we don't go past buffer end
  assert(block_start + block_size <= buffer.size());

  return buffer.subspan(block_start, block_size);
}

/*
 * CONVERT LAYER TO TYPED SPAN
 *
 * DeepStream layers contain raw void* buffers. This function wraps them
 * in a type-safe span for safe access.
 *
 * Parameters:
 *   layer: DeepStream layer info containing buffer and dimensions
 *
 * Returns:
 *   Typed span over the layer's data buffer
 */
template <typename T>
auto layer_to_span(const NvDsInferLayerInfo &layer) -> std::span<const T> {
  // Calculate total number of elements in the tensor
  // e.g., for shape [100, 4]: 100 * 4 = 400 elements
  std::size_t layer_size = 1;
  for (unsigned int i = 0; i < layer.inferDims.numDims; i++) {
    layer_size *= layer.inferDims.d[i];
  }

  // Create typed span from raw buffer
  return std::span<const T>(static_cast<T *>(layer.buffer), layer_size);
}

// ============================================================================
// DETECTION PARSING - MAIN LOGIC (modify confidence and box conversion calls)
// ============================================================================

// ============================================================================
// MAIN DETECTION PARSING LOGIC - CUSTOMIZE CONFIDENCE AND BOX CONVERSION
// ============================================================================

/*
 * PARSE SINGLE DETECTION
 *
 * This function takes the raw tensors for one detection and converts them
 * into DeepStream's standardized detection format. This is where you combine
 * the confidence calculation and box coordinate conversion.
 *
 * Parameters:
 *   boxes: Box coordinates for this detection (format depends on your model)
 *   classes: Class logits/probabilities for this detection
 *   params: DeepStream configuration parameters (thresholds, etc.)
 *   width, height: Input image dimensions for coordinate scaling
 *
 * Returns:
 *   Complete detection info if valid, nullopt if filtered out
 */
template <typename T>
auto parse_detection(std::span<const T> boxes, std::span<const T> classes,
                     const NvDsInferParseDetectionParams &params,
                     unsigned int width, unsigned int height)
    -> std::optional<NvDsInferObjectDetectionInfo> {
  // =======================================================================
  // STEP 1: COMPUTE CONFIDENCE SCORE - CHOOSE APPROPRIATE METHOD
  // =======================================================================

  // CHANGE THIS: Select confidence calculation based on your model type
  //
  // For DETR-based models (RFDETR, RT-DETR):
  auto best = focal_softmax_of_best_logit(classes, std::span{params.perClassPreclusterThreshold});
  //
  // For traditional models (SSD, Faster R-CNN):
  // auto best = standard_softmax(classes);
  //
  // For models with direct confidence scores:
  // auto best = std::make_pair(argmax(classes), classes[argmax(classes)]);

  // If confidence calculation returned nullopt, detection is filtered out
  if (!best) return std::nullopt;

  // =======================================================================
  // STEP 2: CONVERT BOX COORDINATES - CHOOSE APPROPRIATE FORMAT
  // =======================================================================

  // CHANGE THIS: Select box conversion based on your model's coordinate format
  //
  // For center format [cx, cy, w, h] (DETR, YOLO, etc.):
  auto [x1, y1, x2, y2] = convert_center_boxes(boxes, width, height);
  //
  // For corner format [x1, y1, x2, y2] (SSD, Faster R-CNN, etc.):
  // auto [x1, y1, x2, y2] = convert_corner_boxes(boxes, width, height);

  // =======================================================================
  // STEP 3: POPULATE DEEPSTREAM DETECTION STRUCTURE
  // =======================================================================

  // This is the standard DeepStream output format - do not modify
  NvDsInferObjectDetectionInfo pred;

  // Class ID from confidence calculation
  pred.classId = best->first;

  // Confidence score from confidence calculation
  pred.detectionConfidence = best->second;

  // Bounding box coordinates (top-left corner + width/height)
  pred.left = x1;        // X coordinate of top-left corner
  pred.top = y1;         // Y coordinate of top-left corner
  pred.width = x2 - x1;  // Box width
  pred.height = y2 - y1; // Box height

  return pred;
}

// ============================================================================
// MAIN ENTRY POINT - GENERIC DEEPSTREAM INTERFACE
// ============================================================================

/*
 * STEP 4: Update function name and validation logic
 *
 * The function signature must remain exactly as shown - this is required by DeepStream.
 * Only change the function name and internal validation logic.
 */

// ============================================================================
// MAIN ENTRY POINT - DEEPSTREAM INTERFACE (FIXED SIGNATURE - DO NOT MODIFY)
// ============================================================================

/*
 * DEEPSTREAM CUSTOM PARSER ENTRY POINT
 *
 * This is the main function called by NVIDIA DeepStream's nvinfer plugin.
 * The function signature is FIXED and required by DeepStream - do not change it.
 *
 * CHANGE the function name to match your model, but keep the signature identical.
 *
 * Parameters (provided by DeepStream):
 *   layers: All output tensors from your model inference
 *   network: Network information (input dimensions, etc.)
 *   params: Parsing parameters from DeepStream config
 *   detections: Output vector to fill with parsed detections
 *
 * Returns:
 *   true on success, false on error (will stop the pipeline)
 */
extern "C" auto deepstream_custom_bbox_parser(  // CHANGE: Rename for your model
    const std::vector<NvDsInferLayerInfo> &layers,
    const NvDsInferNetworkInfo &network,
    const NvDsInferParseDetectionParams &params,
    std::vector<NvDsInferObjectDetectionInfo> &detections) -> bool {

  // =======================================================================
  // STEP 1: LOCATE REQUIRED OUTPUT TENSORS
  // =======================================================================

  // Find the tensor containing bounding box coordinates
  auto layer_boxes = find_layer(layers, Layer::Boxes::NAME, Layer::Boxes::TYPE);

  // Find the tensor containing class probabilities/logits
  auto layer_classes = find_layer(layers, Layer::Classes::NAME, Layer::Classes::TYPE);

  // Verify both required tensors were found
  if (!layer_boxes || !layer_classes) {
    std::cerr << "Custom Parser: Unable to find output layers named \""
              << Layer::Boxes::NAME << "\" and \"" << Layer::Classes::NAME
              << "\". Did you pass the right engine?\n"
              << "Available layers:\n";
    std::for_each(layers.begin(), layers.end(), [](const auto &layer) {
      std::cerr << "\t- " << layer.layerName << "\n";
    });
    return false;  // Fatal error - stop pipeline
  }

  // =======================================================================
  // STEP 2: VALIDATE TENSOR DIMENSIONS
  // =======================================================================

  // Check that tensors have expected number of dimensions
  auto layer_classes_num_dims = layer_classes->inferDims.numDims;
  auto layer_boxes_num_dims = layer_boxes->inferDims.numDims;

  if (Layer::Classes::Dims::NUM_DIMS != layer_classes_num_dims ||
      Layer::Boxes::Dims::NUM_DIMS != layer_boxes_num_dims) {
    std::cerr << "Custom Parser: Layer dimension mismatch.\n"
              << "\t- " << Layer::Classes::NAME << ": expected "
              << Layer::Classes::Dims::NUM_DIMS << "D, got "
              << layer_classes_num_dims << "D\n"
              << "\t- " << Layer::Boxes::NAME << ": expected "
              << Layer::Boxes::Dims::NUM_DIMS << "D, got "
              << layer_boxes_num_dims << "D\n";
    return false;
  }

  // Extract actual tensor dimensions for validation
  const std::span<const unsigned int, NVDSINFER_MAX_DIMS> layer_boxes_dims{
      layer_boxes->inferDims.d};
  auto num_detections_boxes = layer_boxes_dims[Layer::Boxes::Dims::DETECTIONS];
  auto num_box_params = layer_boxes_dims[Layer::Boxes::Dims::BOXES];

  // CHANGE: Validate box parameter count matches your expected format
  if (Layer::Boxes::SIZE != num_box_params) {
    std::cerr << "Custom Parser: Expected " << Layer::Boxes::SIZE
              << " box parameters, got " << num_box_params << "\n";
    return false;
  }

  const std::span<const unsigned int, NVDSINFER_MAX_DIMS> layer_classes_dims{
      layer_classes->inferDims.d};
  auto num_detections_classes = layer_classes_dims[Layer::Classes::Dims::DETECTIONS];
  auto num_classes = layer_classes_dims[Layer::Classes::Dims::CLASSES];

  // Verify number of classes matches DeepStream configuration
  if (params.numClassesConfigured != num_classes) {
    std::cerr << "Custom Parser: Configured " << params.numClassesConfigured
              << " classes, but model outputs " << num_classes << " classes\n";
    return false;
  }

  // Ensure both tensors have same number of detections
  if (num_detections_boxes != num_detections_classes) {
    std::cerr << "Custom Parser: Detection count mismatch between boxes ("
              << num_detections_boxes << ") and classes (" << num_detections_classes << ")\n";
    return false;
  }

  // =======================================================================
  // STEP 3: CONVERT RAW TENSORS TO TYPE-SAFE SPANS
  // =======================================================================

  // Wrap raw buffers in type-safe spans for safe access
  auto tensor_classes = layer_to_span<float>(*layer_classes);  // [num_detections, num_classes]
  auto tensor_boxes = layer_to_span<float>(*layer_boxes);      // [num_detections, 4]

  // Get network input dimensions for coordinate scaling
  auto width = network.width;
  auto height = network.height;

  // =======================================================================
  // STEP 4: PROCESS ALL DETECTIONS
  // =======================================================================

  // Pre-allocate space for efficiency (may have fewer valid detections after filtering)
  detections.reserve(num_detections_classes);

  // Process each detection in the batch
  for (unsigned int i = 0; i < num_detections_classes; ++i) {
    // Extract i-th detection's data from batched tensors
    auto classes = view<float>(tensor_classes, i, num_classes);        // Class logits
    auto boxes = view<float>(tensor_boxes, i, Layer::Boxes::SIZE);     // Box coordinates

    // Parse detection using model-specific logic
    auto detection = parse_detection(boxes, classes, params, width, height);

    // Skip detections that were filtered out (background, low confidence, etc.)
    if (!detection) continue;

    // Add valid detection to output
    detections.push_back(*detection);
  }

  return true;  // Success - pipeline continues
}

// ============================================================================
// COMPILE-TIME SIGNATURE VALIDATION - DO NOT MODIFY
// ============================================================================

/*
 * COMPILE-TIME TYPE CHECK
 *
 * This line ensures that your parser function has the correct signature
 * expected by DeepStream. If you get a compilation error here, it means
 * your function signature doesn't match what DeepStream expects.
 *
 * The NvDsInferParseCustomFunc type is defined by DeepStream as:
 *   bool (*)(const std::vector<NvDsInferLayerInfo>&,
 *            const NvDsInferNetworkInfo&,
 *            const NvDsInferParseDetectionParams&,
 *            std::vector<NvDsInferObjectDetectionInfo>&)
 *
 * CHANGE: Update the function name to match your parser function
 */
namespace {
[[maybe_unused]] const NvDsInferParseCustomFunc check_signature =
    deepstream_custom_bbox_parser;  // CHANGE: Must match your function name above
}
