// ============================================================================
// RAEIPHI Edge Inference — Unit Tests
// Validates tensor ops, layer correctness, and end-to-end inference
// Author: Kymarli Fisher
// ============================================================================
#include "occupancy_model.hpp"
#include <cassert>
#include <cmath>

using namespace raeiphi;

int tests_passed = 0;
int tests_failed = 0;

#define TEST(name) \
    std::cout << "  TEST: " << name << "... "; \
    try {

#define PASS() \
    std::cout << "PASS\n"; tests_passed++; \
    } catch (const std::exception& e) { \
        std::cout << "FAIL: " << e.what() << "\n"; tests_failed++; }

#define ASSERT_EQ(a, b) \
    if ((a) != (b)) throw std::runtime_error( \
        std::to_string(a) + " != " + std::to_string(b))

#define ASSERT_NEAR(a, b, tol) \
    if (std::fabs((a) - (b)) > (tol)) throw std::runtime_error( \
        std::to_string(a) + " !~ " + std::to_string(b))

#define ASSERT_TRUE(cond) \
    if (!(cond)) throw std::runtime_error("assertion failed")

// ─── Tensor Tests ───────────────────────────────────────────────────────────

void test_tensor_creation() {
    TEST("Tensor 1D creation")
        Tensor t({10});
        ASSERT_EQ(t.size(), 10);
        ASSERT_EQ(t.dim(0), 10);
        ASSERT_NEAR(t(0), 0.0f, 1e-6f);
    PASS()

    TEST("Tensor 2D creation")
        Tensor t({3, 4});
        ASSERT_EQ(t.size(), 12);
        ASSERT_EQ(t.dim(0), 3);
        ASSERT_EQ(t.dim(1), 4);
    PASS()

    TEST("Tensor 3D indexing")
        Tensor t({2, 3, 4});
        t(1, 2, 3) = 42.0f;
        ASSERT_NEAR(t(1, 2, 3), 42.0f, 1e-6f);
        ASSERT_NEAR(t(0, 0, 0), 0.0f, 1e-6f);
    PASS()

    TEST("Tensor fill")
        Tensor t({5}, 0.0f);
        t.fill(3.14f);
        for (int i = 0; i < 5; ++i)
            ASSERT_NEAR(t(i), 3.14f, 1e-6f);
    PASS()
}

// ─── Layer Tests ────────────────────────────────────────────────────────────

void test_relu() {
    TEST("ReLU activation")
        Tensor input({5});
        input(0) = -2.0f; input(1) = -0.5f; input(2) = 0.0f;
        input(3) = 0.5f;  input(4) = 2.0f;
        auto output = relu(input);
        ASSERT_NEAR(output(0), 0.0f, 1e-6f);
        ASSERT_NEAR(output(1), 0.0f, 1e-6f);
        ASSERT_NEAR(output(2), 0.0f, 1e-6f);
        ASSERT_NEAR(output(3), 0.5f, 1e-6f);
        ASSERT_NEAR(output(4), 2.0f, 1e-6f);
    PASS()
}

void test_softmax() {
    TEST("Softmax normalization")
        Tensor logits({3});
        logits(0) = 1.0f; logits(1) = 2.0f; logits(2) = 3.0f;
        auto probs = softmax(logits);
        float sum = probs[0] + probs[1] + probs[2];
        ASSERT_NEAR(sum, 1.0f, 1e-5f);
        ASSERT_TRUE(probs[2] > probs[1]);
        ASSERT_TRUE(probs[1] > probs[0]);
    PASS()

    TEST("Softmax numerical stability")
        Tensor logits({3});
        logits(0) = 1000.0f; logits(1) = 1001.0f; logits(2) = 1002.0f;
        auto probs = softmax(logits);
        float sum = probs[0] + probs[1] + probs[2];
        ASSERT_NEAR(sum, 1.0f, 1e-5f);
        ASSERT_TRUE(!std::isnan(probs[0]));
        ASSERT_TRUE(!std::isinf(probs[0]));
    PASS()
}

void test_max_pool() {
    TEST("MaxPool1d kernel=2")
        Tensor input({1, 4});
        input(0, 0) = 1.0f; input(0, 1) = 3.0f;
        input(0, 2) = 2.0f; input(0, 3) = 4.0f;
        auto output = max_pool1d(input, 2);
        ASSERT_EQ(output.dim(1), 2);
        ASSERT_NEAR(output(0, 0), 3.0f, 1e-6f);
        ASSERT_NEAR(output(0, 1), 4.0f, 1e-6f);
    PASS()
}

void test_adaptive_avg_pool() {
    TEST("AdaptiveAvgPool1d")
        Tensor input({1, 8});
        for (int i = 0; i < 8; ++i) input(0, i) = static_cast<float>(i);
        auto output = adaptive_avg_pool1d(input, 4);
        ASSERT_EQ(output.dim(1), 4);
        ASSERT_NEAR(output(0, 0), 0.5f, 1e-6f);   // avg(0, 1)
        ASSERT_NEAR(output(0, 1), 2.5f, 1e-6f);   // avg(2, 3)
    PASS()
}

void test_linear() {
    TEST("Linear layer")
        Linear fc(3, 2);
        // Manually set weights: identity-like
        float w[] = {1, 0, 0,  0, 1, 0};  // [2, 3]
        float b[] = {0.1f, 0.2f};
        fc.load_weights(w, b);

        Tensor input({3});
        input(0) = 1.0f; input(1) = 2.0f; input(2) = 3.0f;
        auto output = fc.forward(input);
        ASSERT_NEAR(output(0), 1.1f, 1e-5f);   // 1*1 + 0*2 + 0*3 + 0.1
        ASSERT_NEAR(output(1), 2.2f, 1e-5f);   // 0*1 + 1*2 + 0*3 + 0.2
    PASS()
}

void test_batchnorm() {
    TEST("BatchNorm1d (eval mode)")
        BatchNorm1d bn(2);
        float gamma[] = {1.0f, 2.0f};
        float beta[]  = {0.0f, 1.0f};
        float mean[]  = {0.0f, 0.0f};
        float var[]   = {1.0f, 1.0f};
        bn.load_params(gamma, beta, mean, var);

        Tensor input({2});
        input(0) = 1.0f; input(1) = 1.0f;
        auto output = bn.forward(input);
        ASSERT_NEAR(output(0), 1.0f, 1e-4f);   // gamma*1 + beta = 1*1 + 0
        ASSERT_NEAR(output(1), 3.0f, 1e-4f);   // gamma*1 + beta = 2*1 + 1
    PASS()
}

void test_scaler() {
    TEST("StandardScaler transform")
        StandardScaler scaler;
        scaler.load_from_vectors({1.0f, 2.0f, 3.0f}, {2.0f, 2.0f, 2.0f});
        auto result = scaler.transform({3.0f, 4.0f, 5.0f});
        ASSERT_NEAR(result[0], 1.0f, 1e-6f);   // (3-1)/2
        ASSERT_NEAR(result[1], 1.0f, 1e-6f);   // (4-2)/2
        ASSERT_NEAR(result[2], 1.0f, 1e-6f);   // (5-3)/2
    PASS()

    TEST("StandardScaler dimension check")
        StandardScaler scaler;
        scaler.load_from_vectors({1.0f, 2.0f}, {1.0f, 1.0f});
        bool threw = false;
        try { scaler.transform({1.0f, 2.0f, 3.0f}); }
        catch (...) { threw = true; }
        ASSERT_TRUE(threw);
    PASS()
}

// ─── End-to-End Tests ───────────────────────────────────────────────────────

void test_model_e2e() {
    TEST("OccupancyCNN end-to-end inference")
        OccupancyCNN model;
        model.init_random(42);

        std::vector<float> input(ModelConfig::N_FEATURES, 0.5f);
        auto result = model.predict(input);

        ASSERT_TRUE(result.predicted_class >= 0);
        ASSERT_TRUE(result.predicted_class < ModelConfig::N_CLASSES);
        ASSERT_TRUE(result.confidence > 0.0f);
        ASSERT_TRUE(result.confidence <= 1.0f);
        ASSERT_TRUE(result.latency_ms > 0.0f);

        // Probabilities must sum to 1
        float sum = 0.0f;
        for (float p : result.probabilities) sum += p;
        ASSERT_NEAR(sum, 1.0f, 1e-4f);
    PASS()

    TEST("Deterministic inference")
        OccupancyCNN model;
        model.init_random(42);

        std::vector<float> input(ModelConfig::N_FEATURES, 0.5f);
        auto r1 = model.predict(input);
        auto r2 = model.predict(input);
        ASSERT_EQ(r1.predicted_class, r2.predicted_class);
        ASSERT_NEAR(r1.confidence, r2.confidence, 1e-6f);
    PASS()

    TEST("Different inputs produce valid outputs")
        OccupancyCNN model;
        model.init_random(42);

        for (int seed = 0; seed < 10; ++seed) {
            std::srand(seed);
            std::vector<float> input(ModelConfig::N_FEATURES);
            for (auto& v : input)
                v = static_cast<float>(std::rand()) / RAND_MAX;
            auto r = model.predict(input);
            ASSERT_TRUE(r.predicted_class >= 0);
            ASSERT_TRUE(r.predicted_class < ModelConfig::N_CLASSES);
            float sum = 0;
            for (float p : r.probabilities) {
                ASSERT_TRUE(p >= 0.0f);
                sum += p;
            }
            ASSERT_NEAR(sum, 1.0f, 1e-4f);
        }
    PASS()
}

void test_benchmark() {
    TEST("Benchmark runs without error")
        OccupancyCNN model;
        model.init_random(42);
        std::vector<float> input(ModelConfig::N_FEATURES, 0.5f);
        auto stats = run_benchmark(model, input, 100);
        ASSERT_TRUE(stats.mean_ms > 0.0f);
        ASSERT_TRUE(stats.p50_ms <= stats.p95_ms);
        ASSERT_TRUE(stats.p95_ms <= stats.p99_ms);
        ASSERT_TRUE(stats.min_ms <= stats.mean_ms);
        ASSERT_TRUE(stats.mean_ms <= stats.max_ms);
    PASS()
}

// ─── Main ───────────────────────────────────────────────────────────────────

int main() {
    std::cout << "============================================================\n";
    std::cout << "  RAEIPHI Edge Inference — Test Suite\n";
    std::cout << "============================================================\n\n";

    test_tensor_creation();
    test_relu();
    test_softmax();
    test_max_pool();
    test_adaptive_avg_pool();
    test_linear();
    test_batchnorm();
    test_scaler();
    test_model_e2e();
    test_benchmark();

    std::cout << "\n============================================================\n";
    std::cout << "  Results: " << tests_passed << " passed, "
              << tests_failed << " failed\n";
    std::cout << "============================================================\n";

    return tests_failed > 0 ? 1 : 0;
}
