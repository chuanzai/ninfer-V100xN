#include "media/decode/vision_patches.h"

#include <algorithm>
#include <array>
#include <thread>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>

namespace ninfer::media::decode {
namespace {

// Each pass has independent rows. Only the submitting thread invokes the
// cancellation callback. Joining before the next pass publishes every row.
template<class Work>
void resize_rows(int height, int width, const std::function<void()>& checkpoint,
                 const Work& render) {
    const int count = static_cast<std::size_t>(height)*width >= 262144 && height>=16 ? 6 : 1;
    std::array<std::jthread,5> workers;
    for (int i = 1; i < count; ++i) {
        workers[i-1] = std::jthread([&,i](std::stop_token stop) {
            for (int y = height*i/count; y < height*(i+1)/count; ++y) {
                if (stop.stop_requested()) return;
                render(y);
            }
        });
    }
    for (int y = 0; y < height/count; ++y) {
        if (y % 16 == 0 && checkpoint) checkpoint();
        render(y);
    }
    for (auto& worker : workers) if (worker.joinable()) worker.join();
    if (checkpoint) checkpoint();
}

constexpr int kFactor=kVisionPatch*kVisionMerge;

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " overflow");
    }
    return a * b;
}

int round_even(double value) { return static_cast<int>(std::nearbyint(value)); }
// Vertical filtering accumulates in float. Widening the result before
// rounding cannot add precision and prevents packed float conversion.
int round_pixel(float value) { return static_cast<int>(std::nearbyint(value)); }

double cubic(double x) {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<float> weights;
};

Coefficients coefficients(int input, int output) {
    Coefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output + 1));
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 2.0 * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = cubic((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<float>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw std::runtime_error("bicubic resize produced zero weights"); }
        const int first = out.offsets[static_cast<std::size_t>(dst)];
        for (std::size_t i = static_cast<std::size_t>(first); i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<float>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

std::uint16_t to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

const std::array<std::uint16_t, 256>& normalization_lut() {
    static const std::array<std::uint16_t, 256> values = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t value = 0; value < out.size(); ++value) {
            out[value] = to_bf16(static_cast<float>(value) / 127.5f - 1.0f);
        }
        return out;
    }();
    return values;
}

void write_patch(const std::array<const Image*, kVisionTemporal>& frames, int grid_y, int grid_x,
                 std::uint16_t* destination) {
    const auto& lut            = normalization_lut();
    std::size_t local          = 0;
    for (int channel = 0; channel < 3; ++channel) {
        for (int temporal = 0; temporal < kVisionTemporal; ++temporal) {
            if (temporal && frames[0] == frames[1]) {
                constexpr auto plane = kVisionPatch * kVisionPatch;
                std::copy_n(destination + local - plane, plane, destination + local);
                local += plane;
                continue;
            }
            const Image& frame = *frames[static_cast<std::size_t>(temporal)];
            for (int y = 0; y < kVisionPatch; ++y) {
                const std::uint8_t* source =
                    frame.rgb.data() +
                    (static_cast<std::size_t>(grid_y * kVisionPatch + y) * frame.width +
                     grid_x * kVisionPatch) *
                        3 +
                    channel;
                for (int x = 0; x < kVisionPatch; ++x) {
                    destination[local++] = lut[source[static_cast<std::size_t>(x) * 3]];
                }
            }
        }
    }
}

} // namespace

ImageSize smart_resize_image(int height, int width, std::uint64_t min_pixels, std::uint64_t max_pixels) {
    if (height <= 0 || width <= 0 || min_pixels == 0 || max_pixels < min_pixels) {
        throw std::invalid_argument("invalid image resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("image aspect ratio must be at most 200");
    }
    int h                    = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                    = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const std::uint64_t area = checked_mul(std::max(h, 0), std::max(w, 0), "image area");
    if (area > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (area < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return {h, w};
}

ImageSize smart_resize_video(int frames, int height, int width, std::uint64_t min_pixels,
                        std::uint64_t max_pixels) {
    if (frames <= 0 || height < kFactor || width < kFactor || min_pixels == 0 ||
        max_pixels < min_pixels) {
        throw std::invalid_argument("invalid video resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("video aspect ratio must be at most 200");
    }
    int h                      = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                      = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const int padded_frames    = ((frames + kVisionTemporal - 1) / kVisionTemporal) * kVisionTemporal;
    const std::uint64_t volume = checked_mul(
        static_cast<std::uint64_t>(padded_frames),
        checked_mul(static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(w), "video area"),
        "video pixels");
    if (volume > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(frames) * height * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (volume < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(frames) * height * width));
        h                 = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w                 = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return {h, w};
}

Image resize_bicubic(const Image& input, ImageSize size,
                                    const std::function<void()>& checkpoint) {
    if (input.width == size.w && input.height == size.h) { return input; }

    const Coefficients vertical   = coefficients(input.height, size.h);
    std::vector<std::uint8_t> temp;
    const auto* pixels = input.rgb.data();
    if (input.width != size.w) {
        const Coefficients horizontal = coefficients(input.width, size.w);
        temp.resize(static_cast<std::size_t>(input.height) * size.w * 3);
        resize_rows(input.height, size.w, checkpoint, [&](int y) {
            for (int x = 0; x < size.w; ++x) {
                const int first        = horizontal.offsets[static_cast<std::size_t>(x)];
                const int last         = horizontal.offsets[static_cast<std::size_t>(x + 1)];
                const int source_begin = horizontal.starts[static_cast<std::size_t>(x)];
                std::array<float, 3> value{};
                const std::uint8_t* source =
                    input.rgb.data() + (static_cast<std::size_t>(y) * input.width + source_begin) * 3;
                for (int i = first; i < last; ++i, source += 3) {
                    const float weight = horizontal.weights[static_cast<std::size_t>(i)];
                    value[0] += weight * source[0];
                    value[1] += weight * source[1];
                    value[2] += weight * source[2];
                }
                std::uint8_t* destination =
                    temp.data() + (static_cast<std::size_t>(y) * size.w + x) * 3;
                for (int c = 0; c < 3; ++c) {
                    destination[c] =
                        static_cast<std::uint8_t>(std::clamp(round_even(value[c]), 0, 255));
                }
            }
        });
        pixels = temp.data();
    }

    Image out;
    out.width  = size.w;
    out.height = size.h;
    out.rgb.resize(static_cast<std::size_t>(size.h) * size.w * 3);
    resize_rows(size.h, size.w, checkpoint, [&](int y) {
        const int first        = vertical.offsets[static_cast<std::size_t>(y)];
        const int last         = vertical.offsets[static_cast<std::size_t>(y + 1)];
        const int source_begin = vertical.starts[static_cast<std::size_t>(y)];
        // RGB channels share the same vertical filter. Accumulate contiguous
        // strips so the compiler can vectorize without reassociating taps.
        constexpr int strip = 96;
        const int stride = size.w * 3;
        // A vertically constant strip rounds back to its source bytes:
        // for at most eight normalized cubic taps, even the worst-case
        // FP32 accumulation error stays much smaller than half a pixel.
        const auto* line=pixels+static_cast<std::size_t>(source_begin)*stride;
        if(last>first && last-first<=8 &&
           std::memcmp(line,line+stride,static_cast<std::size_t>(last-first-1)*stride)==0){
            std::memcpy(out.rgb.data()+static_cast<std::size_t>(y)*stride,line,stride);
            return;
        }
        for (int x = 0; x < stride; x += strip) {
            const int length = std::min(strip, stride - x);
            float values[strip]{};
            for (int i = first; i < last; ++i) {
                const auto* source = pixels + static_cast<std::size_t>(source_begin+i-first)*stride + x;
                const float weight = vertical.weights[i];
                for (int c = 0; c < length; ++c) values[c] += weight * source[c];
            }
            auto* destination = out.rgb.data() + static_cast<std::size_t>(y)*stride + x;
            for (int c = 0; c < length; ++c)
                destination[c] = static_cast<std::uint8_t>(std::clamp(round_pixel(values[c]), 0, 255));
        }
    });
    return out;
}

void write_vision_patch_pair(const Image& first,const Image& second,std::span<std::uint16_t> output,
                             const std::function<void()>& checkpoint) {
    if (first.height<=0 || first.width<=0 || first.height%kFactor || first.width%kFactor ||
        first.height!=second.height || first.width!=second.width) {
        throw std::invalid_argument("invalid vision patch pair dimensions");
    }
    const auto height=first.height/kVisionPatch;
    const auto width=first.width/kVisionPatch;
    const auto expected=static_cast<std::size_t>(height)*width*kVisionPatchFeatures;
    if (output.size()!=expected) { throw std::invalid_argument("invalid vision patch pair extent"); }
    const std::array<const Image*, kVisionTemporal> frames{&first,&second};
    resize_rows(height,first.width*kVisionPatch,checkpoint,[&](int grid_y){
        const int block_y=grid_y/kVisionMerge;
        const int merge_y=grid_y%kVisionMerge;
        for (int block_x=0;block_x<width/kVisionMerge;++block_x) {
            const std::size_t base=static_cast<std::size_t>(block_y*width+block_x*kVisionMerge+merge_y)*kVisionMerge;
            for (int merge_x=0;merge_x<kVisionMerge;++merge_x) {
                write_patch(frames,grid_y,block_x*kVisionMerge+merge_x,
                            output.data()+(base+merge_x)*kVisionPatchFeatures);
            }
        }
    });
}

} // namespace ninfer::media::decode
