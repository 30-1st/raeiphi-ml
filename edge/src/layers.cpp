// ============================================================================
// Neural Network Layers — Conv1d, BatchNorm1d, Linear, activations, pooling
// ============================================================================
#include "occupancy_model.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace raeiphi {

// --- Conv1d ------------------------------------------------------------------

Conv1d::Conv1d(int in_channels, int out_channels, int kernel_size, int padding)
    : in_ch_(in_channels), out_ch_(out_channels),
      kernel_size_(kernel_size), padding_(padding),
      weight_({out_channels, in_channels, kernel_size}),
      bias_({out_channels}, 0.0f) {}

void Conv1d::init_random(unsigned seed) {
    std::srand(seed);
    float scale = std::sqrt(2.0f / (in_ch_ * kernel_size_));
    for (int i = 0; i < weight_.size(); ++i)
        weight_.data()[i] = scale * (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 2.0f;
    bias_.fill(0.0f);
}

void Conv1d::load_weights(const float* w, const float* b) {
    std::memcpy(weight_.data(), w, weight_.size() * sizeof(float));
    std::memcpy(bias_.data(), b, out_ch_ * sizeof(float));
}

Tensor Conv1d::forward(const Tensor& input) const {
    // input: [in_ch, length]
    int in_len  = input.dim(1);
    int out_len = in_len + 2 * padding_ - kernel_size_ + 1;

    Tensor output({out_ch_, out_len}, 0.0f);

    for (int oc = 0; oc < out_ch_; ++oc) {
        for (int pos = 0; pos < out_len; ++pos) {
            float sum = bias_(oc);
            for (int ic = 0; ic < in_ch_; ++ic) {
                for (int k = 0; k < kernel_size_; ++k) {
                    int in_pos = pos + k - padding_;
                    if (in_pos >= 0 && in_pos < in_len) {
                        sum += weight_(oc, ic, k) * input(ic, in_pos);
                    }
                }
            }
            output(oc, pos) = sum;
        }
    }
    return output;
}

// --- BatchNorm1d -------------------------------------------------------------

BatchNorm1d::BatchNorm1d(int num_features, float eps)
    : num_features_(num_features), eps_(eps),
      gamma_({num_features}, 1.0f),
      beta_({num_features}, 0.0f),
      running_mean_({num_features}, 0.0f),
      running_var_({num_features}, 1.0f) {}

void BatchNorm1d::init_random(unsigned seed) {
    // Default init: gamma=1, beta=0, mean=0, var=1 (identity transform)
    gamma_.fill(1.0f);
    beta_.fill(0.0f);
    running_mean_.fill(0.0f);
    running_var_.fill(1.0f);
}

void BatchNorm1d::load_params(const float* gamma, const float* beta,
                               const float* running_mean, const float* running_var) {
    std::memcpy(gamma_.data(), gamma, num_features_ * sizeof(float));
    std::memcpy(beta_.data(), beta, num_features_ * sizeof(float));
    std::memcpy(running_mean_.data(), running_mean, num_features_ * sizeof(float));
    std::memcpy(running_var_.data(), running_var, num_features_ * sizeof(float));
}

Tensor BatchNorm1d::forward(const Tensor& input) const {
    // input: [channels, length] or [channels]
    if (input.shape().size() == 1) {
        // 1D case (after flatten, for FC layers)
        Tensor output({num_features_});
        for (int c = 0; c < num_features_; ++c) {
            float norm = (input(c) - running_mean_(c)) /
                         std::sqrt(running_var_(c) + eps_);
            output(c) = gamma_(c) * norm + beta_(c);
        }
        return output;
    }

    // 2D case: [channels, length]
    int length = input.dim(1);
    Tensor output({num_features_, length});
    for (int c = 0; c < num_features_; ++c) {
        float inv_std = 1.0f / std::sqrt(running_var_(c) + eps_);
        for (int l = 0; l < length; ++l) {
            float norm = (input(c, l) - running_mean_(c)) * inv_std;
            output(c, l) = gamma_(c) * norm + beta_(c);
        }
    }
    return output;
}

// --- Activation / Pooling ----------------------------------------------------

Tensor relu(const Tensor& input) {
    Tensor output(input.shape());
    for (int i = 0; i < input.size(); ++i)
        output.data()[i] = std::max(0.0f, input.data()[i]);
    return output;
}

Tensor max_pool1d(const Tensor& input, int kernel_size) {
    // input: [channels, length]
    int channels = input.dim(0);
    int in_len   = input.dim(1);
    int out_len  = in_len / kernel_size;

    Tensor output({channels, out_len});
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < out_len; ++i) {
            float max_val = -1e30f;
            for (int k = 0; k < kernel_size; ++k) {
                max_val = std::max(max_val, input(c, i * kernel_size + k));
            }
            output(c, i) = max_val;
        }
    }
    return output;
}

Tensor adaptive_avg_pool1d(const Tensor& input, int output_size) {
    int channels = input.dim(0);
    int in_len   = input.dim(1);

    Tensor output({channels, output_size});
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < output_size; ++i) {
            int start = (i * in_len) / output_size;
            int end   = ((i + 1) * in_len) / output_size;
            float sum = 0.0f;
            for (int j = start; j < end; ++j)
                sum += input(c, j);
            output(c, i) = sum / static_cast<float>(end - start);
        }
    }
    return output;
}

Tensor flatten(const Tensor& input) {
    Tensor output({input.size()});
    std::memcpy(output.data(), input.data(), input.size() * sizeof(float));
    return output;
}

// --- Linear ------------------------------------------------------------------

Linear::Linear(int in_features, int out_features)
    : in_(in_features), out_(out_features),
      weight_({out_features, in_features}),
      bias_({out_features}, 0.0f) {}

void Linear::init_random(unsigned seed) {
    std::srand(seed);
    float scale = std::sqrt(2.0f / in_);
    for (int i = 0; i < weight_.size(); ++i)
        weight_.data()[i] = scale * (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 2.0f;
    bias_.fill(0.0f);
}

void Linear::load_weights(const float* w, const float* b) {
    std::memcpy(weight_.data(), w, weight_.size() * sizeof(float));
    std::memcpy(bias_.data(), b, out_ * sizeof(float));
}

Tensor Linear::forward(const Tensor& input) const {
    Tensor output({out_}, 0.0f);
    for (int o = 0; o < out_; ++o) {
        float sum = bias_(o);
        for (int i = 0; i < in_; ++i)
            sum += weight_(o, i) * input(i);
        output(o) = sum;
    }
    return output;
}

// --- Softmax -----------------------------------------------------------------

std::vector<float> softmax(const Tensor& logits) {
    int n = logits.size();
    std::vector<float> result(n);

    float max_val = *std::max_element(logits.data(), logits.data() + n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        result[i] = std::exp(logits.data()[i] - max_val);
        sum += result[i];
    }
    for (int i = 0; i < n; ++i)
        result[i] /= sum;

    return result;
}

}  // namespace raeiphi
