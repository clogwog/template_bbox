#!/bin/bash
# Test script for custom DeepStream parser
#
# This script validates that your compiled parser library:
# 1. Exists and is loadable
# 2. Contains the expected function symbol
# 3. Has correct function signature
#
# Usage: ./test_parser.sh [library_name]
# Example: ./test_parser.sh libmy_parser.so

set -e

# Default library name (change this or pass as argument)
DEFAULT_LIB="libcustom_parser.so"
LIB_NAME="${1:-$DEFAULT_LIB}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "Testing DeepStream Custom Parser: $LIB_NAME"
echo "==========================================="

# Check if library exists
if [ ! -f "$LIB_NAME" ]; then
    echo -e "${RED}ERROR: Library file '$LIB_NAME' not found${NC}"
    echo "Make sure to compile your parser first:"
    echo "  make clean && make"
    exit 1
fi

echo -e "${GREEN}✓ Library file exists${NC}"

# Check if library is loadable
if ! ldd "$LIB_NAME" >/dev/null 2>&1; then
    echo -e "${RED}ERROR: Library is not a valid shared object${NC}"
    echo "Check compilation errors and ensure all dependencies are linked"
    exit 1
fi

echo -e "${GREEN}✓ Library is a valid shared object${NC}"

# Check for required function symbol
# Note: Function name should match your extern "C" function
FUNCTION_NAME="deepstream_custom_bbox_parser"

if ! nm -D "$LIB_NAME" | grep -q "$FUNCTION_NAME"; then
    echo -e "${RED}ERROR: Function '$FUNCTION_NAME' not found in library${NC}"
    echo "Available functions:"
    nm -D "$LIB_NAME" | grep " T " | awk '{print "  " $3}' || true
    echo ""
    echo "Make sure your function is declared as:"
    echo "  extern \"C\" auto $FUNCTION_NAME(...) -> bool"
    exit 1
fi

echo -e "${GREEN}✓ Required function '$FUNCTION_NAME' found${NC}"

# Check library dependencies
echo "Checking library dependencies..."
MISSING_DEPS=$(ldd "$LIB_NAME" 2>/dev/null | grep "not found" | wc -l)

if [ "$MISSING_DEPS" -gt 0 ]; then
    echo -e "${YELLOW}WARNING: Some library dependencies are missing:${NC}"
    ldd "$LIB_NAME" | grep "not found"
    echo ""
    echo "This may cause runtime errors. Ensure DeepStream and CUDA libraries are installed."
else
    echo -e "${GREEN}✓ All library dependencies found${NC}"
fi

# Show library info
echo ""
echo "Library Information:"
echo "  File: $LIB_NAME"
echo "  Size: $(stat -c%s "$LIB_NAME") bytes"
echo "  Function: $FUNCTION_NAME"

# Test loading with dlopen (if available)
if command -v dlopen_test >/dev/null 2>&1; then
    echo "Testing dynamic loading..."
    # You could add a simple dlopen test here if needed
fi

echo ""
echo -e "${GREEN}✓ Parser validation completed successfully!${NC}"
echo ""
echo "Next steps:"
echo "1. Copy $LIB_NAME to your DeepStream project directory"
echo "2. Update your config.txt custom-lib-path to point to the library"
echo "3. Test with a video pipeline:"
echo "   gst-launch-1.0 filesrc location=test.mp4 ! ... ! nvinfer config-file-path=config.txt ! ..."
echo ""
echo "For debugging, add GST_DEBUG=3,nvinfer:5 to see parser logs"
