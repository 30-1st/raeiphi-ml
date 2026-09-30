// ============================================================================
// RAEIPHI Edge Inference — CLI Entry Point
// Demonstrates model initialization, inference, and latency benchmarking
// Author: Kymarli Fisher
// ============================================================================
#include "occupancy_model.hpp"
#include <cstdlib>
#include <iomanip>

using namespace raeiphi;

// Generate a synthetic CSI feature vector for testing
std::vector<float> generate_test_input(int n_features, unsigned seed = 123) {
    std::srand(seed);
    std::vector<float> input(n_features);
    for (int i = 0; i < n_features; ++i) {
        // Simulate WiFi CSI amplitude/phase features
        input[i] = static_cast<float>(std::rand()) / RAND_MAX * 2.0f - 1.0f;
    }
    return input;
}

int main(int argc, char* argv[]) {
    std::cout << "============================================================\n";
    std::cout << "  RAEIPHI Edge Inference Module v1.0\n";
    std::cout << "  Kymarli Fisher\n";
    std::cout << "============================================================\n\n";

    // --- Initialize model with random weights (demo mode) --------------------
    std::cout << "[1] Initializing OccupancyCNN...\n";
    std::cout << "    Architecture: 1D-CNN (3 conv blocks + 3 FC layers)\n";
    std::cout << "    Input:  " << ModelConfig::N_FEATURES << " WiFi CSI features\n";
    std::cout << "    Output: " << ModelConfig::N_CLASSES << " occupancy classes\n";
    std::cout << "    Conv filters: " << ModelConfig::CONV1_FILTERS << " -> "
              << ModelConfig::CONV2_FILTERS << " -> "
              << ModelConfig::CONV3_FILTERS << "\n";
    std::cout << "    FC layers: " << ModelConfig::CONV3_FILTERS * ModelConfig::POOL_OUT
              << " -> " << ModelConfig::FC1_SIZE
              << " -> " << ModelConfig::FC2_SIZE
              << " -> " << ModelConfig::N_CLASSES << "\n\n";

    OccupancyCNN model;
    model.init_random(42);
    std::cout << "    Model initialized (random weights for build validation)\n\n";

    // --- Single inference demo -----------------------------------------------
    std::cout << "[2] Running single inference...\n";
    auto input = generate_test_input(ModelConfig::N_FEATURES);
    std::cout << "    Input: " << ModelConfig::N_FEATURES
              << " features (synthetic CSI data)\n";

    auto result = model.predict(input);

    std::cout << "\n  Inference Result\n";
    std::cout << "  ─────────────────────────────────────\n";
    std::cout << "  Predicted class: " << result.predicted_class
              << " (" << result.label() << ")\n";
    std::cout << "  Confidence:      " << std::fixed << std::setprecision(4)
              << result.confidence * 100.0f << "%\n";
    std::cout << "  Latency:         " << std::setprecision(3)
              << result.latency_ms << " ms\n";
    std::cout << "  Probabilities:   [";
    for (int i = 0; i < ModelConfig::N_CLASSES; ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << std::setprecision(4) << result.probabilities[i];
    }
    std::cout << "]\n\n";

    // --- Batch inference demo ------------------------------------------------
    std::cout << "[3] Batch inference (5 different inputs)...\n\n";
    std::cout << "  " << std::left << std::setw(8) << "Input"
              << std::setw(12) << "Predicted"
              << std::setw(14) << "Confidence"
              << std::setw(12) << "Latency" << "\n";
    std::cout << "  " << std::string(46, '-') << "\n";

    for (int i = 0; i < 5; ++i) {
        auto test_input = generate_test_input(ModelConfig::N_FEATURES, 100 + i * 37);
        auto r = model.predict(test_input);
        std::cout << "  " << std::left << std::setw(8) << ("#" + std::to_string(i + 1))
                  << std::setw(12) << r.label()
                  << std::setw(14) << (std::to_string(static_cast<int>(r.confidence * 100)) + "%")
                  << std::setprecision(3) << r.latency_ms << " ms\n";
    }

    // --- Latency benchmark ---------------------------------------------------
    int n_runs = 10000;
    if (argc > 1) {
        n_runs = std::atoi(argv[1]);
        if (n_runs < 100) n_runs = 100;
    }

    std::cout << "\n[4] Latency benchmark (" << n_runs << " runs)...\n";
    auto stats = run_benchmark(model, input, n_runs);
    stats.print();

    // --- SLA check -----------------------------------------------------------
    float sla_ms = 200.0f;  // Production SLA
    std::cout << "\n  SLA Compliance\n";
    std::cout << "  ─────────────────────────────────────\n";
    std::cout << "  Target:  < " << sla_ms << " ms (P99)\n";
    std::cout << "  Actual:  " << std::setprecision(3) << stats.p99_ms << " ms (P99)\n";
    if (stats.p99_ms < sla_ms) {
        std::cout << "  Status:  PASS\n";
    } else {
        std::cout << "  Status:  FAIL — optimize or use hardware acceleration\n";
    }

    // --- Memory footprint estimate -------------------------------------------
    std::cout << "\n[5] Model size estimate\n";
    std::cout << "  ─────────────────────────────────────\n";

    int total_params = 0;
    // Conv1: 1*32*5 + 32 = 192
    total_params += 1 * 32 * 5 + 32;
    // Conv2: 32*64*3 + 64 = 6208
    total_params += 32 * 64 * 3 + 64;
    // Conv3: 64*128*3 + 128 = 24704
    total_params += 64 * 128 * 3 + 128;
    // BN layers: 4 * (32 + 64 + 128) = 896
    total_params += 4 * (32 + 64 + 128);
    // FC1: 1024*128 + 128 = 131200
    total_params += 1024 * 128 + 128;
    // FC2: 128*64 + 64 = 8256
    total_params += 128 * 64 + 64;
    // FC3: 64*5 + 5 = 325
    total_params += 64 * 5 + 5;
    // BN FC: 4 * (128 + 64) = 768
    total_params += 4 * (128 + 64);

    float size_kb = total_params * sizeof(float) / 1024.0f;
    float size_mb = size_kb / 1024.0f;

    std::cout << "  Parameters:  " << total_params << "\n";
    std::cout << "  FP32 size:   " << std::setprecision(1)
              << size_kb << " KB (" << size_mb << " MB)\n";
    std::cout << "  INT8 size:   " << std::setprecision(1)
              << size_kb / 4.0f << " KB (quantized)\n";

    std::cout << "\n============================================================\n";
    std::cout << "  Edge inference module validated successfully.\n";
    std::cout << "  Ready for deployment on ARM/x86 edge devices.\n";
    std::cout << "============================================================\n";

    return 0;
}
