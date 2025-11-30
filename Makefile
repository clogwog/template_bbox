# Makefile for DeepStream Custom Parser
#
# This Makefile compiles your custom bounding box parser into a shared library
# that can be used by NVIDIA DeepStream's nvinfer plugin.
#
# Usage:
#   make clean && make
#   # Or specify target: make libmy_parser.so

# ============================================================================
# CONFIGURATION - MODIFY THESE FOR YOUR SETUP
# ============================================================================

# Your parser source file (change this to your filename)
PARSER_SRC = custom_bbox_parser_template.cpp

# Output library name (change this to match your function name)
LIBRARY_NAME = libcustom_parser.so

# DeepStream installation path (adjust for your system)
# Common locations:
# - x86_64: /opt/nvidia/deepstream/deepstream
# - Jetson: /usr/local/deepstream
DEEPSTREAM_PATH = /opt/nvidia/deepstream/deepstream

# CUDA installation path
CUDA_PATH = /usr/local/cuda

# Architecture-specific settings
# For x86_64:
ARCH_INCLUDES = -I/usr/include/x86_64-linux-gnu
ARCH_LIBS =

# For Jetson (uncomment and modify):
# ARCH_INCLUDES = -I/usr/include/aarch64-linux-gnu
# ARCH_LIBS = -L/usr/lib/aarch64-linux-gnu

# ============================================================================
# COMPILER SETTINGS
# ============================================================================

CXX = g++
CXXFLAGS = -std=c++20 -fPIC -shared -Wall -Wextra -O3 -DNDEBUG
INCLUDES = \
    -I$(DEEPSTREAM_PATH)/sources/includes \
    -I$(CUDA_PATH)/include \
    $(ARCH_INCLUDES)

LIBS = \
    -lnvdsinfer_custom_impl \
    -L$(DEEPSTREAM_PATH)/lib \
    $(ARCH_LIBS)

# ============================================================================
# BUILD TARGETS
# ============================================================================

.PHONY: all clean help

# Default target
all: $(LIBRARY_NAME)

# Main compilation target
$(LIBRARY_NAME): $(PARSER_SRC)
	@echo "Compiling $(PARSER_SRC) -> $(LIBRARY_NAME)"
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(LIBS) $< -o $@
	@echo "Successfully built $(LIBRARY_NAME)"

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -f *.so *.o

# Show help
help:
	@echo "DeepStream Custom Parser Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all       - Build the parser library (default)"
	@echo "  clean     - Remove build artifacts"
	@echo "  help      - Show this help"
	@echo ""
	@echo "Configuration:"
	@echo "  Edit the variables at the top of this Makefile to match your setup"
	@echo ""
	@echo "Example usage:"
	@echo "  make clean && make"
	@echo "  # Copy the resulting .so file to your DeepStream project"

# ============================================================================
# DEVELOPMENT TARGETS
# ============================================================================

# Check for required headers
check-deps:
	@echo "Checking for required DeepStream headers..."
	@if [ -f "$(DEEPSTREAM_PATH)/sources/includes/nvdsinfer.h" ]; then \
		echo "✓ nvdsinfer.h found"; \
	else \
		echo "✗ nvdsinfer.h not found at $(DEEPSTREAM_PATH)"; \
		exit 1; \
	fi
	@if [ -f "$(DEEPSTREAM_PATH)/sources/includes/nvdsinfer_custom_impl.h" ]; then \
		echo "✓ nvdsinfer_custom_impl.h found"; \
	else \
		echo "✗ nvdsinfer_custom_impl.h not found at $(DEEPSTREAM_PATH)"; \
		exit 1; \
	fi
	@echo "Dependencies OK"

# Show compilation command without executing
dry-run:
	@echo "Compilation command:"
	@echo "$(CXX) $(CXXFLAGS) $(INCLUDES) $(LIBS) $(PARSER_SRC) -o $(LIBRARY_NAME)"

# ============================================================================
# COMMON ISSUES AND SOLUTIONS
# ============================================================================

# If you get "undefined reference" errors, you may need to add more library paths:
# LIBS += -L/path/to/deepstream/lib -L/path/to/cuda/lib64

# For Jetson platforms, you might need:
# LIBS += -L/usr/lib/aarch64-linux-gnu/tegra

# If compilation fails with C++20 features, try C++17:
# CXXFLAGS = -std=c++17 -fPIC -shared -Wall -Wextra -O3 -DNDEBUG

# For debug builds:
# CXXFLAGS = -std=c++20 -fPIC -shared -Wall -Wextra -g -DDEBUG
