# RAEIPHI Edge Inference Module

Pure C++17 implementation of the RAEIPHI OccupancyCNN for edge deployment on ARM/x86 devices. Zero external dependencies.

**Author:** Kymarli Fisher

## Architecture

Reimplements the PyTorch 1D-CNN (97.7% F1) in hand-coded C++:

- **3 Conv Blocks:** Conv1d → BatchNorm1d → ReLU → MaxPool1d/AdaptiveAvgPool1d
- **3 FC Layers:** Linear(1024→128) → Linear(128→64) → Linear(64→5)
- **Input:** 224 WiFi CSI features (StandardScaler normalized)
- **Output:** 5 occupancy classes (empty, 1, 2, 3, 4+ people)

## Quick Start

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Run tests (17 unit tests)
./raeiphi_tests

# Run inference demo + benchmark
./raeiphi_inference
```

## Performance

| Metric | Value |
|--------|-------|
| Parameters | 172,549 |
| FP32 Size | 674 KB |
| INT8 Size | 168 KB (quantized) |
| P50 Latency | ~8 ms |
| P99 Latency | ~18 ms |
| SLA Target | < 200 ms (P99) |

## File Structure

```
edge/
├── CMakeLists.txt              # CMake build (C++17, -O3 -march=native)
├── include/
│   └── occupancy_model.hpp     # Full API: Tensor, layers, CNN, benchmark
├── src/
│   ├── tensor.cpp              # Multi-dimensional tensor with stride indexing
│   ├── layers.cpp              # Conv1d, BatchNorm1d, Linear, ReLU, pooling, softmax
│   ├── model.cpp               # OccupancyCNN forward pass + StandardScaler
│   └── main.cpp                # CLI demo: inference, batch, benchmark, SLA check
└── tests/
    └── test_inference.cpp      # 17 unit tests covering tensors, layers, e2e
```

## Loading Trained Weights

The demo runs with random weights for build validation. To load your trained PyTorch weights:

```cpp
OccupancyCNN model;
model.load_weights("path/to/weights.bin");
```

Export from PyTorch:
```python
# In your training script
torch.save(model.state_dict(), "weights.bin")
# Or use the binary export in ml/export_weights.py
```
