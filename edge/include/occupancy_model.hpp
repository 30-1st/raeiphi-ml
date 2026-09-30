// ============================================================================
// RAEIPHI Edge Inference Module — OccupancyModel Header
// Lightweight C++ inference for WiFi CSI-based occupancy detection
// Author: Kymarli Fisher
// ============================================================================
#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace raeiphi {

// --- Configuration -----------------------------------------------------------
struct ModelConfig {
    static constexpr int N_FEATURES    = 224;   // Selected feature count
    static constexpr int N_CLASSES     = 5;     // Occupancy levels: 0-4+
    static constexpr int CONV1_FILTERS = 32;
    static constexpr int CONV2_FILTERS = 64;
    static constexpr int CONV3_FILTERS = 128;
    static constexpr int FC1_SIZE      = 128;
    static constexpr int FC2_SIZE      = 64;
    static constexpr float DROPOUT     = 0.0f;  // Disabled at inference
    static constexpr int POOL_OUT      = 8;     // AdaptiveAvgPool1d output
};

// --- Inference Result --------------------------------------------------------
struct InferenceResult {
    int    predicted_class;        // 0–4
    float  confidence;             // Max softmax probability
    float  latency_ms;             // Inference time in milliseconds
    std::array<float, ModelConfig::N_CLASSES> probabilities;  // Full softmax

    std::string label() const {
        switch (predicted_class) {
            case 0: return "empty";
            case 1: return "1 person";
            case 2: return "2 people";
            case 3: return "3 people";
            default: return "4+ people";
        }
    }
};

// --- Scaler ------------------------------------------------------------------
class StandardScaler {
public:
    StandardScaler() = default;

    void load(const std::string& mean_path, const std::string& scale_path);
    void load_from_vectors(const std::vector<float>& mean,
                           const std::vector<float>& scale);

    std::vector<float> transform(const std::vector<float>& input) const;
    int n_features() const { return static_cast<int>(mean_.size()); }

private:
    std::vector<float> mean_;
    std::vector<float> scale_;
};

// --- Lightweight Tensor (1D, 2D, 3D) ----------------------------------------
class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::vector<int> shape);
    Tensor(std::vector<int> shape, float fill_val);

    float& operator()(int i);
    float  operator()(int i) const;
    float& operator()(int i, int j);
    float  operator()(int i, int j) const;
    float& operator()(int i, int j, int k);
    float  operator()(int i, int j, int k) const;

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }
    int size() const { return static_cast<int>(data_.size()); }
    const std::vector<int>& shape() const { return shape_; }
    int dim(int d) const { return shape_[d]; }

    void fill(float val);

private:
    std::vector<float> data_;
    std::vector<int>   shape_;
    std::vector<int>   strides_;

    void compute_strides();
};

// --- Conv1d Layer ------------------------------------------------------------
class Conv1d {
public:
    Conv1d(int in_channels, int out_channels, int kernel_size, int padding = 0);

    // Initialize with random weights for demonstration
    void init_random(unsigned seed = 42);
    void load_weights(const float* w, const float* b);

    Tensor forward(const Tensor& input) const;  // input: [in_ch, length]

    int in_channels()  const { return in_ch_; }
    int out_channels() const { return out_ch_; }

private:
    int in_ch_, out_ch_, kernel_size_, padding_;
    Tensor weight_;  // [out_ch, in_ch, kernel_size]
    Tensor bias_;    // [out_ch]
};

// --- BatchNorm1d Layer -------------------------------------------------------
class BatchNorm1d {
public:
    explicit BatchNorm1d(int num_features, float eps = 1e-5f);

    void init_random(unsigned seed = 42);
    void load_params(const float* gamma, const float* beta,
                     const float* running_mean, const float* running_var);

    Tensor forward(const Tensor& input) const;  // input: [channels, length]

private:
    int    num_features_;
    float  eps_;
    Tensor gamma_, beta_, running_mean_, running_var_;
};

// --- Activation / Pooling Functions ------------------------------------------
Tensor relu(const Tensor& input);
Tensor max_pool1d(const Tensor& input, int kernel_size);
Tensor adaptive_avg_pool1d(const Tensor& input, int output_size);
Tensor flatten(const Tensor& input);

// --- Linear Layer ------------------------------------------------------------
class Linear {
public:
    Linear(int in_features, int out_features);

    void init_random(unsigned seed = 42);
    void load_weights(const float* w, const float* b);

    Tensor forward(const Tensor& input) const;  // input: [in_features]

private:
    int in_, out_;
    Tensor weight_;  // [out, in]
    Tensor bias_;    // [out]
};

// --- Softmax -----------------------------------------------------------------
std::vector<float> softmax(const Tensor& logits);

// --- OccupancyCNN Model ------------------------------------------------------
class OccupancyCNN {
public:
    OccupancyCNN();

    // Initialize with random weights (for build/benchmark validation)
    void init_random(unsigned seed = 42);

    // Load trained weights from binary file
    void load_weights(const std::string& path);

    // Run inference on raw (unscaled) feature vector
    InferenceResult predict(const std::vector<float>& features) const;

    // Run inference on pre-scaled feature vector
    InferenceResult predict_scaled(const std::vector<float>& scaled) const;

    // Benchmark: average latency over N runs
    float benchmark(const std::vector<float>& features, int n_runs = 1000) const;

    // Access scaler
    StandardScaler& scaler() { return scaler_; }
    const StandardScaler& scaler() const { return scaler_; }

private:
    // Conv block layers
    Conv1d      conv1_, conv2_, conv3_;
    BatchNorm1d bn1_,   bn2_,   bn3_;

    // FC layers
    Linear      fc1_, fc2_, fc3_;
    BatchNorm1d bn_fc1_, bn_fc2_;

    // Scaler
    StandardScaler scaler_;

    Tensor forward(const std::vector<float>& scaled_input) const;
};

// --- Benchmark Utilities -----------------------------------------------------
struct BenchmarkStats {
    float mean_ms;
    float std_ms;
    float min_ms;
    float max_ms;
    float p50_ms;
    float p95_ms;
    float p99_ms;
    int   n_runs;

    void print() const;
};

BenchmarkStats run_benchmark(const OccupancyCNN& model,
                             const std::vector<float>& input,
                             int n_runs = 10000);

}  // namespace raeiphi
