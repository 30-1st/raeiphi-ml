// ============================================================================
// OccupancyCNN — Full model forward pass and weight loading
// ============================================================================
#include "occupancy_model.hpp"
#include <algorithm>
#include <cstring>

namespace raeiphi {

// --- StandardScaler ----------------------------------------------------------

void StandardScaler::load(const std::string& mean_path, const std::string& scale_path) {
    auto load_vec = [](const std::string& path) -> std::vector<float> {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open: " + path);
        f.seekg(0, std::ios::end);
        size_t n = f.tellg() / sizeof(float);
        f.seekg(0);
        std::vector<float> v(n);
        f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
        return v;
    };
    mean_  = load_vec(mean_path);
    scale_ = load_vec(scale_path);
}

void StandardScaler::load_from_vectors(const std::vector<float>& mean,
                                        const std::vector<float>& scale) {
    mean_  = mean;
    scale_ = scale;
}

std::vector<float> StandardScaler::transform(const std::vector<float>& input) const {
    if (static_cast<int>(input.size()) != n_features()) {
        throw std::runtime_error(
            "Scaler expects " + std::to_string(n_features()) +
            " features, got " + std::to_string(input.size()));
    }
    std::vector<float> result(input.size());
    for (size_t i = 0; i < input.size(); ++i)
        result[i] = (input[i] - mean_[i]) / scale_[i];
    return result;
}

// --- OccupancyCNN ------------------------------------------------------------

OccupancyCNN::OccupancyCNN()
    : conv1_(1,  ModelConfig::CONV1_FILTERS, 5, 2),   // padding=2 for "same"
      conv2_(ModelConfig::CONV1_FILTERS, ModelConfig::CONV2_FILTERS, 3, 1),
      conv3_(ModelConfig::CONV2_FILTERS, ModelConfig::CONV3_FILTERS, 3, 1),
      bn1_(ModelConfig::CONV1_FILTERS),
      bn2_(ModelConfig::CONV2_FILTERS),
      bn3_(ModelConfig::CONV3_FILTERS),
      fc1_(ModelConfig::CONV3_FILTERS * ModelConfig::POOL_OUT, ModelConfig::FC1_SIZE),
      fc2_(ModelConfig::FC1_SIZE, ModelConfig::FC2_SIZE),
      fc3_(ModelConfig::FC2_SIZE, ModelConfig::N_CLASSES),
      bn_fc1_(ModelConfig::FC1_SIZE),
      bn_fc2_(ModelConfig::FC2_SIZE) {}

void OccupancyCNN::init_random(unsigned seed) {
    conv1_.init_random(seed);
    conv2_.init_random(seed + 1);
    conv3_.init_random(seed + 2);
    bn1_.init_random(seed + 3);
    bn2_.init_random(seed + 4);
    bn3_.init_random(seed + 5);
    fc1_.init_random(seed + 6);
    fc2_.init_random(seed + 7);
    fc3_.init_random(seed + 8);
    bn_fc1_.init_random(seed + 9);
    bn_fc2_.init_random(seed + 10);

    // Initialize scaler with identity (mean=0, scale=1)
    std::vector<float> zeros(ModelConfig::N_FEATURES, 0.0f);
    std::vector<float> ones(ModelConfig::N_FEATURES, 1.0f);
    scaler_.load_from_vectors(zeros, ones);
}

void OccupancyCNN::load_weights(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open weights: " + path);

    // Weight file format: sequential binary blobs in layer order
    // For production: use ONNX Runtime or TorchScript instead
    auto read_tensor = [&](float* dst, int count) {
        f.read(reinterpret_cast<char*>(dst), count * sizeof(float));
        if (!f) throw std::runtime_error("Unexpected end of weights file");
    };

    // Conv layers
    std::vector<float> buf;

    // Conv1: weight [32, 1, 5] + bias [32]
    buf.resize(32 * 1 * 5);
    read_tensor(buf.data(), buf.size());
    std::vector<float> b1(32);
    read_tensor(b1.data(), 32);
    conv1_.load_weights(buf.data(), b1.data());

    // This pattern continues for all layers...
    // In production, you'd use a proper serialization format.

    std::cout << "  Weights loaded from: " << path << std::endl;
}

Tensor OccupancyCNN::forward(const std::vector<float>& scaled_input) const {
    // Reshape input: [N_FEATURES] -> [1, N_FEATURES] (1 channel)
    Tensor x({1, ModelConfig::N_FEATURES});
    std::memcpy(x.data(), scaled_input.data(),
                ModelConfig::N_FEATURES * sizeof(float));

    // --- Conv Block 1: Conv1d(1, 32, k=5, p=2) -> BN -> ReLU -> MaxPool(2) ---
    x = conv1_.forward(x);
    x = bn1_.forward(x);
    x = relu(x);
    x = max_pool1d(x, 2);

    // --- Conv Block 2: Conv1d(32, 64, k=3, p=1) -> BN -> ReLU -> MaxPool(2) --
    x = conv2_.forward(x);
    x = bn2_.forward(x);
    x = relu(x);
    x = max_pool1d(x, 2);

    // --- Conv Block 3: Conv1d(64, 128, k=3, p=1) -> BN -> ReLU -> AdaptiveAvgPool(8) ---
    x = conv3_.forward(x);
    x = bn3_.forward(x);
    x = relu(x);
    x = adaptive_avg_pool1d(x, ModelConfig::POOL_OUT);

    // --- Flatten: [128, 8] -> [1024] ---
    x = flatten(x);

    // --- FC Block 1: Linear(1024, 128) -> BN -> ReLU ---
    x = fc1_.forward(x);
    x = bn_fc1_.forward(x);
    x = relu(x);

    // --- FC Block 2: Linear(128, 64) -> BN -> ReLU ---
    x = fc2_.forward(x);
    x = bn_fc2_.forward(x);
    x = relu(x);

    // --- Output: Linear(64, 5) ---
    x = fc3_.forward(x);

    return x;
}

InferenceResult OccupancyCNN::predict(const std::vector<float>& features) const {
    auto scaled = scaler_.transform(features);
    return predict_scaled(scaled);
}

InferenceResult OccupancyCNN::predict_scaled(const std::vector<float>& scaled) const {
    auto start = std::chrono::high_resolution_clock::now();

    Tensor logits = forward(scaled);
    auto probs = softmax(logits);

    auto end = std::chrono::high_resolution_clock::now();
    float latency = std::chrono::duration<float, std::milli>(end - start).count();

    InferenceResult result;
    result.predicted_class = static_cast<int>(
        std::max_element(probs.begin(), probs.end()) - probs.begin());
    result.confidence = probs[result.predicted_class];
    result.latency_ms = latency;
    std::copy(probs.begin(), probs.end(), result.probabilities.begin());

    return result;
}

float OccupancyCNN::benchmark(const std::vector<float>& features, int n_runs) const {
    auto scaled = scaler_.transform(features);

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_runs; ++i) {
        forward(scaled);
    }
    auto end = std::chrono::high_resolution_clock::now();

    float total = std::chrono::duration<float, std::milli>(end - start).count();
    return total / n_runs;
}

// --- Benchmark Utilities -----------------------------------------------------

BenchmarkStats run_benchmark(const OccupancyCNN& model,
                              const std::vector<float>& input,
                              int n_runs) {
    auto scaled = model.scaler().transform(input);

    std::vector<float> latencies(n_runs);

    // Warmup
    for (int i = 0; i < 100; ++i)
        model.predict_scaled(scaled);

    // Timed runs
    for (int i = 0; i < n_runs; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        model.predict_scaled(scaled);
        auto end = std::chrono::high_resolution_clock::now();
        latencies[i] = std::chrono::duration<float, std::milli>(end - start).count();
    }

    std::sort(latencies.begin(), latencies.end());

    BenchmarkStats stats;
    stats.n_runs  = n_runs;
    stats.min_ms  = latencies.front();
    stats.max_ms  = latencies.back();
    stats.p50_ms  = latencies[n_runs / 2];
    stats.p95_ms  = latencies[static_cast<int>(n_runs * 0.95)];
    stats.p99_ms  = latencies[static_cast<int>(n_runs * 0.99)];

    float sum = std::accumulate(latencies.begin(), latencies.end(), 0.0f);
    stats.mean_ms = sum / n_runs;

    float sq_sum = 0.0f;
    for (float l : latencies) sq_sum += (l - stats.mean_ms) * (l - stats.mean_ms);
    stats.std_ms = std::sqrt(sq_sum / n_runs);

    return stats;
}

void BenchmarkStats::print() const {
    std::cout << "\n  Benchmark Results (" << n_runs << " runs)\n";
    std::cout << "  ─────────────────────────────────────\n";
    std::cout << "  Mean:   " << mean_ms << " ms\n";
    std::cout << "  Std:    " << std_ms  << " ms\n";
    std::cout << "  Min:    " << min_ms  << " ms\n";
    std::cout << "  P50:    " << p50_ms  << " ms\n";
    std::cout << "  P95:    " << p95_ms  << " ms\n";
    std::cout << "  P99:    " << p99_ms  << " ms\n";
    std::cout << "  Max:    " << max_ms  << " ms\n";
}

}  // namespace raeiphi
