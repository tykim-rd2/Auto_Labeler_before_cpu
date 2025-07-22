# SAM2 API Utilities

This directory contains refactored utility modules extracted from the original `sam2_inference.py` for better code organization and maintainability.

## Module Structure

### `image_processing.py`
- **Purpose**: Image loading and processing utilities
- **Functions**:
  - `base64_to_image()`: Convert base64 strings to numpy arrays
  - `load_image_from_url_or_path()`: Load images from URLs or local files with caching
  - `validate_image_dimensions()`: Validate and determine output image dimensions

### `mask_processing.py` 
- **Purpose**: Mask processing and polygon extraction
- **Functions**:
  - `process_separated_masks()`: Process individual mask contours with morphology operations
  - `extract_polygon_edges()`: Extract polygon coordinates from binary masks
  - `create_exclusion_mask()`: Generate masks to exclude existing polygon areas
  - `filter_mask_by_exclusion()`: Apply exclusion masks to SAM2 results

### `sam2_predictor.py`
- **Purpose**: SAM2 model prediction and prompt processing
- **Classes**:
  - `SAM2Predictor`: Encapsulates SAM2 model operations
    - `prepare_prompts()`: Process point/box prompts for inference
    - `predict()`: Execute SAM2 inference with proper GPU handling
    - `process_masks()`: Post-process mask results

### `response_formatter.py`
- **Purpose**: Response formatting and data transformation
- **Functions**:
  - `convert_sam2_to_shapes()`: Transform SAM2 results to shapes format
  - `create_sam_response()`: Generate SAM2 API responses  
  - `create_segment_from_mask_result()`: Create segments from mask processing results

## Benefits of Refactoring

1. **Reduced Complexity**: Main endpoint file reduced from 677 to 237 lines (65% reduction)
2. **Improved Maintainability**: Logical separation of concerns into focused modules
3. **Better Testability**: Individual utilities can be unit tested in isolation
4. **Code Reusability**: Utilities can be shared across different endpoints
5. **Cleaner Imports**: Organized import structure with clear dependencies

## Usage

```python
# In endpoint files
from ..utils.image_processing import load_image_from_url_or_path
from ..utils.sam2_predictor import SAM2Predictor  
from ..utils.response_formatter import create_sam_response
```

## Schema Consolidation

Duplicate schema definitions have been consolidated in:
- `../schemas/sam2.py`: All SAM2-related schemas
- `../schemas/sam_request.py`: Request/response schemas for polygon avoidance API

This eliminates redundancy and provides a single source of truth for data models.