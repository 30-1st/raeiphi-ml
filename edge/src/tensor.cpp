// ============================================================================
// Tensor — Lightweight multi-dimensional array for edge inference
// ============================================================================
#include "occupancy_model.hpp"

namespace raeiphi {

Tensor::Tensor(std::vector<int> shape) : shape_(std::move(shape)) {
    compute_strides();
    int total = 1;
    for (int s : shape_) total *= s;
    data_.resize(total, 0.0f);
}

Tensor::Tensor(std::vector<int> shape, float fill_val) : shape_(std::move(shape)) {
    compute_strides();
    int total = 1;
    for (int s : shape_) total *= s;
    data_.resize(total, fill_val);
}

void Tensor::compute_strides() {
    strides_.resize(shape_.size());
    int stride = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        strides_[i] = stride;
        stride *= shape_[i];
    }
}

float& Tensor::operator()(int i) { return data_[i]; }
float  Tensor::operator()(int i) const { return data_[i]; }

float& Tensor::operator()(int i, int j) {
    return data_[i * strides_[0] + j * strides_[1]];
}
float Tensor::operator()(int i, int j) const {
    return data_[i * strides_[0] + j * strides_[1]];
}

float& Tensor::operator()(int i, int j, int k) {
    return data_[i * strides_[0] + j * strides_[1] + k * strides_[2]];
}
float Tensor::operator()(int i, int j, int k) const {
    return data_[i * strides_[0] + j * strides_[1] + k * strides_[2]];
}

void Tensor::fill(float val) {
    std::fill(data_.begin(), data_.end(), val);
}

}  // namespace raeiphi
